"""Ollama-backed parts against a fake server, and the blind labeling command."""

import json

import httpx
import pytest
from typer.testing import CliRunner

from ragl.cli import app
from ragl.generation import OllamaGenerator
from ragl.gold import GoldSpan, Question
from ragl.judge import OllamaJudge, load_human_labels, load_pairs
from ragl.labeling import blind_order
from ragl.retrievers import ChunkRef

DOCS = {"a.md": "The cat is called Biscuit. The dog is called Rye."}
QUESTION = Question("q", "What is the cat called?", "main", (GoldSpan("a.md", "The cat is called Biscuit."),), ("Biscuit",))


def fake_ollama(response, digest="abcdef1234567890"):
    prompts = []

    def handler(request):
        if request.url.path == "/api/tags":
            return httpx.Response(200, json={"models": [{"name": "tiny:latest", "digest": digest}]})
        prompts.append(json.loads(request.content)["prompt"])
        return httpx.Response(200, json={"response": response})

    return httpx.Client(transport=httpx.MockTransport(handler)), prompts


def test_generator_sees_only_retrieved_text():
    client, prompts = fake_ollama(" Biscuit. ")
    g = OllamaGenerator("tiny", client=client)
    g.bind_corpus(DOCS)
    assert g.answer(QUESTION, [ChunkRef("c", "a.md", 0, 26, 1.0), ChunkRef("bad", "a.md", -1, -1, 0.5)]) == "Biscuit."
    assert "The cat is called Biscuit." in prompts[0] and "Rye" not in prompts[0]
    g.answer(QUESTION, [])
    assert "passages" not in prompts[1]


def test_model_identity_follows_the_weights():
    names = []
    for digest in ("a" * 20, "b" * 20):
        client, _ = fake_ollama("1", digest)
        judge = OllamaJudge("tiny")
        judge.client = client
        names.append((OllamaGenerator("tiny", client=client).name, judge.model))
    assert names[0][0] != names[1][0] and names[0][1] != names[1][1]
    with pytest.raises(RuntimeError, match="ollama pull"):
        OllamaGenerator("absent", client=client).name


def test_label_command_is_blind_and_resumes(tmp_path):
    rows = [
        {"pair_id": f"p{i}", "question_id": f"q{i}", "question": "?", "answers": [{"id": "sys-a", "text": f"A{i}"}, {"id": "sys-b", "text": f"B{i}"}]}
        for i in range(8)
    ]
    pairs_path, out = tmp_path / "pairs.jsonl", tmp_path / "labels.jsonl"
    pairs_path.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    pairs = load_pairs(pairs_path)
    assert len({blind_order(p)[0][0] for p in pairs}) == 2  # both systems appear first

    args = ["label", "--pairs", str(pairs_path), "--out", str(out)]
    first = CliRunner().invoke(app, args, input="1\nt\nq\n")
    assert first.exit_code == 0 and "sys-a" not in first.output
    labels = load_human_labels(out)
    assert len(labels) == 4
    assert labels[("q0", blind_order(pairs[0])[0][0])] == 1 and labels[("q0", blind_order(pairs[0])[1][0])] == 0
    assert labels[("q1", "sys-a")] == labels[("q1", "sys-b")] == 1

    second = CliRunner().invoke(app, args, input="2\n" * 6)
    assert second.exit_code == 0 and "[1/6]" in second.output
    assert len(load_human_labels(out)) == 16
