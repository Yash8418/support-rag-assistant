from app.chunking import chunk_markdown, slugify


def test_slugify_removes_punctuation():
    assert slugify("Changing a user's role") == "changing-a-users-role"


def test_one_chunk_per_section():
    md = "# Title\nintro is skipped\n## First\nAlpha beta.\n## Second\nGamma\ndelta.\n"
    chunks = chunk_markdown("doc.md", md)
    assert [c.id for c in chunks] == ["doc.md#first", "doc.md#second"]
    assert chunks[1].text == "Gamma delta."
    assert chunks[0].doc_title == "Title"


def test_empty_sections_are_dropped():
    assert chunk_markdown("d.md", "# T\n## Empty\n\n## Full\ntext\n")[0].section == "Full"


def test_knowledge_base_loads(chunks):
    assert len(chunks) >= 30
    assert len({c.id for c in chunks}) == len(chunks)  # ids are unique
