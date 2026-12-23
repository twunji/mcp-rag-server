"""見出し対応チャンク化のテスト。"""
from src.document_processor import DocumentProcessor


def test_split_into_chunks_is_bounded():
    p = DocumentProcessor()
    chunks = p.split_into_chunks("あ" * 5000, chunk_size=1000, overlap=200)
    assert chunks
    assert max(len(c) for c in chunks) <= 1000


def test_markdown_chunks_carry_breadcrumb():
    p = DocumentProcessor()
    text = "# Top\nintro\n\n## Section A\n" + ("本文です。" * 300) + "\n\n## Section B\n末尾です。"
    chunks = p.split_markdown_into_chunks(text, chunk_size=1000, overlap=200)
    assert chunks
    assert any(c["heading"] == "Top > Section A" for c in chunks)
    assert any(c["heading"] == "Top > Section B" for c in chunks)
    assert any(c["content"].startswith("[Top > Section B]") for c in chunks)
    assert max(len(c["content"]) for c in chunks) <= 1000
