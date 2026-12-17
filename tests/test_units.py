"""Pure unit tests: parsing, chunking, RRF, cost accounting, entity normalisation."""

import uuid
from types import SimpleNamespace

import pytest

from app.guards import cost_usd
from app.ingest.chunking import recursive_chunks, semantic_chunks, split_sentences
from app.ingest.parsers import ParseError, parse
from app.ingest.worker import norm_name
from app.retrieval import Hit, rrf_fuse


def _hit(n: int) -> Hit:
    return Hit(id=uuid.UUID(int=n), document_id=uuid.UUID(int=0), filename="f", content=str(n),
               section=None, page=None, ord=n)


def test_rrf_rewards_agreement():
    a = [_hit(1), _hit(2), _hit(3)]
    b = [_hit(3), _hit(1), _hit(4)]
    fused = rrf_fuse([a, b], k=60)
    assert [h.id.int for h in fused][:2] == [1, 3]  # in both lists near the top
    assert fused[0].rrf == pytest.approx(1 / 61 + 1 / 62)
    assert {h.id.int for h in fused} == {1, 2, 3, 4}


def test_html_parsing_keeps_headings_drops_chrome():
    html = b"<html><nav>menu</nav><h2>Title</h2><p>Body text\nwraps here.</p><script>x()</script></html>"
    d = parse(html, "page.html")
    assert "## Title" in d.text and "menu" not in d.text and "x()" not in d.text
    assert "Body text wraps here." in d.text
    assert d.section_at(len(d.text) - 1) == "Title"


def test_unsupported_type():
    with pytest.raises(ParseError):
        parse(b"x", "malware.exe")


def test_recursive_chunks_track_sections():
    text = "# Alpha\n" + "alpha words. " * 120 + "\n\n# Beta\n" + "beta words. " * 120
    doc = parse(text.encode(), "d.md")
    chunks = recursive_chunks(doc, chunk_size=400, overlap=50)
    assert len(chunks) > 3
    assert chunks[0].section == "Alpha" and chunks[-1].section == "Beta"
    assert all(len(c.content) <= 400 for c in chunks)
    assert chunks[0].embedding_text("d.md").startswith("d.md > Alpha")


async def test_semantic_chunks_cut_at_topic_shift():
    topic_a = " ".join(f"Solar panels convert sunlight into power number {i}." for i in range(12))
    topic_b = " ".join(f"Bakers knead sourdough bread dough batch {i}." for i in range(12))
    doc = parse(f"{topic_a} {topic_b}".encode(), "t.txt")
    chunks = await semantic_chunks(doc, max_size=2000, min_size=100, percentile=95)
    assert len(chunks) >= 2
    assert not any("Solar" in c.content and "Bakers" in c.content for c in chunks)


def test_split_sentences_offsets():
    text = "One here. Two there! Three?"
    sents = split_sentences(text)
    assert [s for s, _ in sents] == ["One here.", "Two there!", "Three?"]
    assert all(text[o:o + len(s)] == s for s, o in sents)


def test_cost_accounting():
    u = SimpleNamespace(input_tokens=1_000_000, output_tokens=100_000, cache_read_input_tokens=0,
                        cache_creation_input_tokens=0)
    assert float(cost_usd("claude-sonnet-5-5", u)) == pytest.approx(3.0)
    assert float(cost_usd("claude-haiku-5-5", u)) == pytest.approx(0.15)


def test_norm_name():
    assert norm_name("The Platform Team") == "platform team"
    assert norm_name("INC-2041") == "inc 2041"
