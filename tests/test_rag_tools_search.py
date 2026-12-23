import json
from unittest.mock import MagicMock

from src.rag_tools import search_handler


def _row(name, rr=0.5, corpus=None):
    return {
        "document_id": f"id-{name}",
        "file_path": f"/tmp/{name}",
        "chunk_index": 1,
        "content": "本文テキスト",
        "similarity": 0.8,
        "rerank_score": rr,
        "metadata": {"original_file_path": f"/kb/{name}", "heading": "見出しA"},
    }


def test_search_json_default_structured():
    svc = MagicMock()
    svc.get_document_count.return_value = 5
    svc.search.return_value = [_row("doc.md", 0.9)]
    res = search_handler({"query": "テスト語"}, svc)
    payload = json.loads(res["content"][0]["text"])
    assert payload["scope"] == "docs"
    assert payload["count"] == 1
    r = payload["results"][0]
    assert r["rank"] == 1 and r["corpus"] == "docs"
    assert r["file"] == "doc.md"
    assert r["source"] == "/kb/doc.md"
    assert r["heading"] == "見出しA"
    assert r["rerank_score"] == 0.9
    assert r["content"] == "本文テキスト"


def test_search_text_format_legacy():
    svc = MagicMock()
    svc.get_document_count.return_value = 5
    svc.search.return_value = [_row("doc.md")]
    res = search_handler({"query": "テスト語", "response_format": "text", "compact": True}, svc)
    assert res["content"][0]["text"].startswith("クエリ 'テスト語' の検索結果")


def test_search_scope_sessions_uses_second_service():
    base = MagicMock()
    base.get_document_count.return_value = 5
    sessions = MagicMock()
    sessions.search.return_value = [_row("session_x.md", 0.7)]
    base._sessions_service = sessions
    res = search_handler({"query": "ログ検索", "scope": "sessions"}, base)
    payload = json.loads(res["content"][0]["text"])
    assert payload["scope"] == "sessions"
    assert payload["results"][0]["corpus"] == "sessions"
    assert base.search.call_count == 0
    sessions.search.assert_called_once()


def test_search_scope_both_sorted_by_rerank():
    base = MagicMock()
    base.get_document_count.return_value = 5
    base.search.return_value = [_row("docs.md", 0.2)]
    sessions = MagicMock()
    sessions.search.return_value = [_row("session_x.md", 0.95)]
    base._sessions_service = sessions
    res = search_handler({"query": "両方", "scope": "both", "limit": 2}, base)
    payload = json.loads(res["content"][0]["text"])
    assert payload["count"] == 2
    assert [r["corpus"] for r in payload["results"]] == ["sessions", "docs"]


def test_search_invalid_scope_is_error():
    svc = MagicMock()
    res = search_handler({"query": "x", "scope": "unknown"}, svc)
    assert res.get("isError") is True
