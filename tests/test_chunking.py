from ragl.chunking import FixedSizeChunker, StructureChunker, build_chunker, chunk_set_content_hash
from ragl.corpus import make_document

TEXT = (
    "# Leave\n\nEveryone gets annual leave. Requests go to your manager.\n\n"
    "| Years | Days |\n|---|---|\n| 0-2 | 20 |\n| 3-5 | 23 |\n| 6+ | 25 |\n\n"
    "## Carry over\n\nUp to five days carry over into the next year."
)


def test_fixed_chunks_cover_document_and_offsets_match_text():
    doc = make_document("leave.md", TEXT)
    chunks = FixedSizeChunker(size=40, overlap=10).split(doc)
    assert chunks[0].start == 0 and chunks[-1].end == len(TEXT)
    for c in chunks:
        assert c.text == TEXT[c.start:c.end]
        assert c.end - c.start <= 40
    for prev, nxt in zip(chunks, chunks[1:]):
        assert nxt.start <= prev.end  # no gaps


def test_fixed_chunker_prefers_whitespace_cuts():
    doc = make_document("d.md", "word " * 50)
    for c in FixedSizeChunker(size=23, overlap=0).split(doc)[:-1]:
        assert doc.text[c.end] == " "


def test_structure_chunker_keeps_table_whole_and_starts_sections_at_headings():
    doc = make_document("leave.md", TEXT)
    chunks = StructureChunker(max_chars=60).split(doc)
    table_start = TEXT.index("| Years")
    table_end = TEXT.index("| 6+ | 25 |") + len("| 6+ | 25 |")
    assert any(c.start <= table_start and c.end >= table_end for c in chunks)
    assert any(c.text.startswith("## Carry over") for c in chunks)
    for c in chunks:
        assert c.text == TEXT[c.start:c.end]


def test_chunking_is_deterministic_and_hash_tracks_content():
    doc = make_document("leave.md", TEXT)
    a = build_chunker("fixed", size=50, overlap=5).split(doc)
    b = build_chunker("fixed@1", size=50, overlap=5).split(doc)
    assert chunk_set_content_hash(a) == chunk_set_content_hash(b)
    changed = build_chunker("fixed", size=50, overlap=5).split(make_document("leave.md", TEXT + " More."))
    assert chunk_set_content_hash(a) != chunk_set_content_hash(changed)
