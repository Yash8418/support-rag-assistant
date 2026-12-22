"""Split Markdown help articles into one chunk per '## ' section."""
import re
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Chunk:
    id: str        # e.g. "06-billing-and-invoices.md#late-payments"
    doc_title: str
    section: str
    text: str


def slugify(heading: str) -> str:
    heading = re.sub(r"[^a-z0-9\s-]", "", heading.lower())
    return re.sub(r"[\s-]+", "-", heading).strip("-")


def chunk_markdown(filename: str, markdown: str) -> list[Chunk]:
    title_match = re.search(r"^# (.+)$", markdown, re.M)
    doc_title = title_match.group(1).strip() if title_match else filename
    chunks = []
    # Each "## Heading" starts a new section; text before the first one is skipped.
    for part in re.split(r"^## ", markdown, flags=re.M)[1:]:
        heading, _, body = part.partition("\n")
        body = " ".join(body.split())
        if body:
            chunks.append(Chunk(f"{filename}#{slugify(heading)}", doc_title, heading.strip(), body))
    return chunks


def load_chunks(kb_dir: Path) -> list[Chunk]:
    chunks: list[Chunk] = []
    for path in sorted(kb_dir.glob("*.md")):
        chunks.extend(chunk_markdown(path.name, path.read_text(encoding="utf-8")))
    return chunks
