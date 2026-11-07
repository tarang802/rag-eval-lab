import pytest

from helpers import write_corpus
from ragl.corpus import EmptyCorpusError, load_directory


def test_manifest_hash_depends_only_on_content(tmp_path):
    a = load_directory(write_corpus(tmp_path / "a", {"x.md": "alpha", "sub/y.md": "beta"}))
    b = load_directory(write_corpus(tmp_path / "b", {"sub/y.md": "beta", "x.md": "alpha"}))
    c = load_directory(write_corpus(tmp_path / "c", {"x.md": "alpha!", "sub/y.md": "beta"}))
    assert a.manifest_hash == b.manifest_hash
    assert a.manifest_hash != c.manifest_hash
    assert [d.doc_id for d in a.documents] == ["sub/y.md", "x.md"]


def test_crlf_and_bom_do_not_change_identity(tmp_path):
    (tmp_path / "u").mkdir()
    (tmp_path / "u" / "a.md").write_bytes(b"line one\nline two\n")
    (tmp_path / "w").mkdir()
    (tmp_path / "w" / "a.md").write_bytes(b"\xef\xbb\xbfline one\r\nline two\r\n")
    assert load_directory(tmp_path / "u").manifest_hash == load_directory(tmp_path / "w").manifest_hash


def test_duplicate_documents_are_collapsed_and_reported(tmp_path):
    snap = load_directory(write_corpus(tmp_path, {"a.md": "same text", "b.md": "same text", "c.md": "other"}))
    assert [d.doc_id for d in snap.documents] == ["a.md", "c.md"]
    assert snap.duplicates == [("b.md", "a.md")]


def test_empty_corpus_is_rejected(tmp_path):
    write_corpus(tmp_path, {"blank.md": "   \n", "image.png": "not text"})
    with pytest.raises(EmptyCorpusError):
        load_directory(tmp_path)
