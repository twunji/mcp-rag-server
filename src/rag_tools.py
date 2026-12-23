"""
RAGツールモジュール

MCPサーバーに登録するRAG関連ツールを提供します。
"""

import json
import os
import re
import threading
import unicodedata

from typing import Dict, Any

from .document_processor import DocumentProcessor
from .embedding_generator import EmbeddingGenerator
from .vector_database import VectorDatabase
from .rag_service import RAGService

from dotenv import load_dotenv

load_dotenv()


def _nfkc(text: str) -> str:
    """NFKC 正規化（全角/半角・互換文字の統一）。日本語の表記揺れ対策。"""
    return unicodedata.normalize("NFKC", text or "")


def _canon_rows():
    """Mnemosyne の canonical_facts を読む（DB の mtime でキャッシュ）。"""
    import sqlite3
    db = os.path.expanduser(os.environ.get("MNEMOSYNE_DB", "~/.hermes/mnemosyne/data/mnemosyne.db"))
    try:
        mtime = os.path.getmtime(db)
    except OSError:
        return []
    if _CANON_CACHE.get("mtime") != mtime:
        try:
            con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
            _CANON_CACHE["rows"] = con.execute(
                "select category, name, body from canonical_facts "
                "where valid_until is null order by id").fetchall()
            con.close()
            _CANON_CACHE["mtime"] = mtime
        except Exception:
            return []
    return _CANON_CACHE.get("rows") or []


def canon_search_handler(params: Dict[str, Any], rag_service: RAGService) -> Dict[str, Any]:
    """canonical facts を、RAG が常駐させている reranker で順位付けする。"""
    query = _nfkc(params.get("query") or "")
    k = int(params.get("k", 3) or 3)
    if not query:
        return {"content": [{"type": "text", "text": "エラー: query が必要です"}], "isError": True}
    rows = _canon_rows()
    if not rows:
        return {"content": [{"type": "text", "text": "canonical_facts を読めませんでした"}], "isError": True}

    # 1) ollama の埋め込みで候補を絞る（モデル追加なし・GPU 追加消費なし）
    try:
        vecs = _canon_vecs(rows)
        qv = _ollama_embed([query], prefix="検索クエリ: ")[0]
        order = sorted(range(len(rows)), key=lambda i: -_cos(qv, vecs[i]))
        picked = order[:max(k, CANON_PREFILTER)]
    except Exception:
        picked = list(range(len(rows)))     # 埋め込み不調時は全件（遅いが動く）
    # 2) 絞った候補だけ常駐 reranker で順位付け
    items = [{"file_path": f"{rows[i][0]}/{rows[i][1]}", "chunk_index": i, "similarity": 0.0,
              "content": f"{rows[i][0]}/{rows[i][1]}: " + " ".join((rows[i][2] or "").split())[:500]}
             for i in picked]
    ranked = rag_service._rerank_results(query, items, k)
    best = float(ranked[0].get("rerank_score", 0.0)) if ranked else 0.0
    verdict = ("確信あり" if best >= 0.20 else ("参考（弱い）" if best >= 0.05 else "低確信（鵜呑みにしない）"))

    lines = [f"query: {query}",
             f"判定: {verdict}  （最高 {best:.3f} / 目安 0.05〜0.2 / canonical {len(rows)}件）"]
    for r in ranked:
        s = float(r.get("rerank_score", 0.0))
        tag = "★" if s >= 0.20 else ("・" if s >= 0.05 else "△")
        body = r.get("content", "")
        lines.append(f"{tag} {s:.3f}  {r.get('file_path','')}")
        lines.append(f"     {body[:180]}")
    return {"content": [{"type": "text", "text": "\n".join(lines)}]}



_CANON_VEC = {"mtime": 0.0, "vecs": []}
OLLAMA_EMBED = os.environ.get("OLLAMA_EMBED_URL", "http://127.0.0.1:11434/api/embed")
CANON_EMB_MODEL = os.environ.get("MNEMOSYNE_EMBEDDING_MODEL", "ruri-v3-310m")
CANON_PREFILTER = int(os.environ.get("CANON_PREFILTER", "40"))


def _ollama_embed(texts, prefix=""):
    import json as _json
    import urllib.request
    body = _json.dumps({"model": CANON_EMB_MODEL,
                        "input": [prefix + t for t in texts]}).encode()
    req = urllib.request.Request(OLLAMA_EMBED, data=body,
                                 headers={"content-type": "application/json"})
    with urllib.request.urlopen(req, timeout=120) as r:
        return _json.loads(r.read())["embeddings"]


def _cos(a, b):
    import math
    s = sum(x * y for x, y in zip(a, b))
    return s / (math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b)) + 1e-9)


def _canon_vecs(rows):
    """canonical 全件の埋め込みを保持（DB mtime でキャッシュ）。"""
    if _CANON_VEC.get("mtime") == _CANON_CACHE.get("mtime") and _CANON_VEC.get("vecs"):
        return _CANON_VEC["vecs"]
    texts = [f"{c}/{n}: " + " ".join((b or "").split())[:500] for c, n, b in rows]
    vecs = []
    for i in range(0, len(texts), 32):
        vecs.extend(_ollama_embed(texts[i:i + 32], prefix="検索文書:"))
    _CANON_VEC["vecs"] = vecs
    _CANON_VEC["mtime"] = _CANON_CACHE.get("mtime")
    return vecs



# ---- BM25 チャネル（CJK bigram FTS5） -------------------------------------
_FTS_DB = os.path.expanduser(os.environ.get(
    "MNEMOSYNE_FTS_DB", "~/.hermes/state/mnemosyne-fts.db"))
_CJK_EXT = os.path.expanduser("~/.hermes/lib/libfts5_cjk.so")
_FTS_STATE = {"sig": None}


def _fts_conn(build=False):
    import sqlite3
    os.makedirs(os.path.dirname(_FTS_DB), exist_ok=True)
    c = sqlite3.connect(_FTS_DB)
    try:
        c.enable_load_extension(True)
        c.load_extension(_CJK_EXT)
    except Exception:
        pass
    return c


def _ensure_fts(rows, sig):
    """canonical+episodic の FTS5(CJK) 索引を、署名が変わったときだけ作り直す。"""
    if _FTS_STATE.get("sig") == sig:
        return
    c = _fts_conn()
    try:
        c.execute("drop table if exists mem_fts")
        c.execute("create virtual table mem_fts using fts5("
                  "content, src UNINDEXED, ref UNINDEXED, tokenize='cjk_unicode61')")
        c.executemany("insert into mem_fts(content, src, ref) values (?,?,?)",
                      [(" ".join(_nfkc(r[2] or "").split()), r[0], r[1]) for r in rows])
        c.commit()
        _FTS_STATE["sig"] = sig
    finally:
        c.close()


def _fts_tokens(query):
    """CJK は空白が無いので bigram に切る（助詞だけの bigram は捨てる）。"""
    import re
    STOP = set("はがをにでとものやへからまでよりしてますたるなだい")
    out = []
    for seg in re.split(r"[\s、。，．!?！？]+", query or ""):
        seg = seg.strip()
        if not seg:
            continue
        if re.fullmatch(r"[0-9A-Za-z_\-\.]{2,}", seg):
            out.append(seg)
            continue
        # ASCII 語と CJK を分ける
        for m in re.finditer(r"[0-9A-Za-z_\-\.]{2,}", seg):
            out.append(m.group(0))
        cjk = re.sub(r"[0-9A-Za-z_\-\.]", "", seg)
        for i in range(len(cjk) - 1):
            bg = cjk[i:i + 2]
            if bg[0] in STOP or bg[1] in STOP:
                continue
            if bg in STOP:
                continue
            out.append(bg)
    seen, res = set(), []
    for t in out:
        if t in seen:
            continue
        seen.add(t)
        res.append('"' + t.replace('"', '') + '"')
    return res[:24]


def _fts_search(query, limit):
    """BM25 で上位を返す（見つからなければ空）。"""
    toks = _fts_tokens(query)
    if not toks:
        return []
    expr = " OR ".join(toks[:12])
    try:
        c = _fts_conn()
        cur = c.execute("select src, ref from mem_fts where mem_fts match ? "
                        "order by bm25(mem_fts) limit ?", (expr, limit))
        out = [tuple(r) for r in cur.fetchall()]
        c.close()
        return out
    except Exception:
        return []

_MEM_CACHE: Dict[str, Any] = {"sig": None, "rows": [], "vecs": {}}



def _parse_ja_range(query: str):
    """日本語の相対表現から (since, until)。無ければ (None, None)。"""
    import calendar
    import datetime as _dt
    now = _dt.datetime.now()
    q = query or ""
    ymd = lambda d: d.strftime("%Y-%m-%d")
    if "今日" in q:
        return ymd(now), ymd(now)
    if "昨日" in q or "きのう" in q:
        d = now - _dt.timedelta(days=1); return ymd(d), ymd(d)
    if "先週" in q:
        start = now - _dt.timedelta(days=now.weekday() + 7)
        return ymd(start), ymd(start + _dt.timedelta(days=6))
    if "今週" in q:
        return ymd(now - _dt.timedelta(days=now.weekday())), ymd(now)
    if "先月" in q:
        end = now.replace(day=1) - _dt.timedelta(days=1)
        return ymd(end.replace(day=1)), ymd(end)
    if "今月" in q:
        return ymd(now.replace(day=1)), ymd(now)
    if "去年" in q or "昨年" in q:
        return f"{now.year-1}-01-01", f"{now.year-1}-12-31"
    m = re.search(r"(20\d{2})[-/年](\d{1,2})月?(?:[-/](\d{1,2})日?)?", q)
    if m:
        y, mo = int(m.group(1)), int(m.group(2))
        if m.group(3):
            d = _dt.date(y, mo, int(m.group(3))); return ymd(d), ymd(d)
        return f"{y}-{mo:02d}-01", f"{y}-{mo:02d}-{calendar.monthrange(y, mo)[1]:02d}"
    m = re.search(r"(\d{4})[-/](\d{2})[-/](\d{2})", q)
    if m:
        return m.group(0), m.group(0)
    m = re.search(r"(\d+)\s*日前", q)
    if m:
        d = now - _dt.timedelta(days=int(m.group(1))); return ymd(d), ymd(d)
    return None, None


_RANGE_PAT = re.compile(r"(先週|今週|先月|今月|昨日|きのう|今日|去年|昨年)"
                        r"|20\d{2}[-/年]\d{1,2}月?(?:[-/]\d{1,2}日?)?"
                        r"|\d{4}[-/]\d{2}[-/]\d{2}|\d+\s*日前")


def _strip_ja_range(q: str) -> str:
    """検索クエリから日付表現を除去（期間はフィルタ側で使う）。"""
    out = _RANGE_PAT.sub(" ", q or "")
    out = re.sub(r"\s*(について|の話|のこと|の件|のやつ|まわり|関連)\s*", " ", out)
    out = re.sub(r"\s*(の|に|で|は|を)\s*", " ", out)
    return re.sub(r"\s+", " ", out).strip() or (q or "")


def _in_range(ts: str, since, until) -> bool:
    if not (since or until):
        return True
    if not ts:
        return True                      # 日付不明は残す（取りこぼし防止）
    day = str(ts)[:10]
    if since and day < since:
        return False
    if until and day > until:
        return False
    return True


def _mem_sig(rows) -> str:
    import hashlib
    h = hashlib.sha256()
    for r in rows:
        src, ref, body = r[0], r[1], r[2]
        h.update(f"{src}|{ref}|{len(body or '')}".encode())
    return h.hexdigest()[:16]


def _mem_rows():
    """canonical(現行) + episodic を1つの候補集合にする。"""
    import sqlite3
    db = os.path.expanduser(os.environ.get("MNEMOSYNE_DB", "~/.hermes/mnemosyne/data/mnemosyne.db"))
    rows = []
    if True:
        rows = []
        try:
            con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
            for cat, name, body, vf in con.execute(
                    "select category, name, body, valid_from from canonical_facts "
                    "where valid_until is null"):
                rows.append(("canonical", f"{cat}/{name}", body or "", str(vf or "")[:10]))
            for mid, body, ts in con.execute(
                    "select id, content, timestamp from episodic_memory"):
                rows.append(("episodic", f"{mid} ({str(ts)[:10]})", body or "", str(ts or "")[:10]))
            con.close()
        except Exception:
            return []
        sig = _mem_sig(rows)
        if _MEM_CACHE.get("sig") != sig:
            _MEM_CACHE["rows"] = rows
            _MEM_CACHE["sig"] = sig      # ベクトルは消さない（増分で埋める）
    return _MEM_CACHE["rows"]


def _mem_vecs(rows):
    """未計算の行だけ埋め込む（新規追加時は数件だけなので数秒で済む）。"""
    cache = _MEM_CACHE.setdefault("vecs", {})
    keys = [f"{r[0]}|{r[1]}|{len(r[2] or '')}" for r in rows]
    missing = [(i, k) for i, k in enumerate(keys) if k not in cache]
    for start in range(0, len(missing), 32):
        chunk = missing[start:start + 32]
        texts = [f"{rows[i][0]}/{rows[i][1]}: " + " ".join(_nfkc(rows[i][2] or "").split())[:500]
                 for i, _ in chunk]
        embs = _ollama_embed(texts, prefix="検索文書:")
        for (i, k), e in zip(chunk, embs):
            cache[k] = e
    # 消えた行のキャッシュを掃除（肥大防止）
    live = set(keys)
    for k in list(cache):
        if k not in live:
            cache.pop(k, None)
    return [cache[k] for k in keys]


def memory_search_handler(params: Dict[str, Any], rag_service: RAGService) -> Dict[str, Any]:
    """canonical + episodic をまとめて候補化し、reranker で順位付けする。"""
    query = _nfkc(params.get("query") or "")
    k = int(params.get("k", 5) or 5)
    per = int(params.get("per_source", "20") or 20)
    # 時間軸（明示 days/since/until > 質問文から自動解釈）
    import datetime as _dt
    since, until = params.get("since") or None, params.get("until") or None
    if params.get("days"):
        since = (_dt.datetime.now() - _dt.timedelta(days=int(params["days"]))).strftime("%Y-%m-%d")
        until = _dt.datetime.now().strftime("%Y-%m-%d")
    auto = False
    if not (since or until):
        since, until = _parse_ja_range(query)
        auto = bool(since or until)
        if auto:
            search_query = _strip_ja_range(query)
            if search_query != query:
                print(f"[memory_search] 期間表現を除去: '{query}' -> '{search_query}'", flush=True)
                query = search_query
    if not query:
        return {"content": [{"type": "text", "text": "エラー: query が必要です"}], "isError": True}
    rows = _mem_rows()
    if not rows:
        return {"content": [{"type": "text", "text": "記憶 DB を読めませんでした"}], "isError": True}

    qv = _ollama_embed([query], prefix="検索クエリ: ")[0]
    vecs = _mem_vecs(rows)

    # --- 候補1: ベクトル（層ごとに top per） ---
    by_ref = {(r[0], r[1]): i for i, r in enumerate(rows)}
    rrf: Dict[int, float] = {}
    RK = 60.0
    for src in ("canonical", "episodic"):
        idx = [i for i, r in enumerate(rows) if r[0] == src]
        idx.sort(key=lambda i: -_cos(qv, vecs[i]))
        for rank, i in enumerate(idx[:per]):
            rrf[i] = rrf.get(i, 0.0) + 1.0 / (RK + rank + 1)

    # --- 候補2: BM25（CJK FTS5） ---
    _ensure_fts(rows, _MEM_CACHE.get("sig"))
    fts_hits = _fts_search(query, per)
    fts_added = 0
    for rank, (src, ref) in enumerate(fts_hits):
        i = by_ref.get((src, ref))
        if i is None:
            continue
        rrf[i] = rrf.get(i, 0.0) + float(os.environ.get("CANON_BM25_WEIGHT", "1.0")) / (RK + rank + 1)
        fts_added += 1

    picked = [i for i, _ in sorted(rrf.items(), key=lambda x: -x[1])][:max(per * 2, 20)]
    if since or until:
        def _keep(i):
            r = rows[i]
            ts = r[3] if len(r) > 3 else ""
            if r[0] == "canonical":
                # 事実は「その時点で既に存在したか」だけを見る（since で切り落とさない）
                return _in_range(ts, None, until)
            return _in_range(ts, since, until)
        picked = [i for i in picked if _keep(i)]
    items = [{"file_path": f"{rows[i][0]} | {rows[i][1]}", "chunk_index": i, "similarity": 0.0,
              "content": f"{rows[i][0]} | {rows[i][1]}: " + " ".join(rows[i][2].split())[:500]}
             for i in picked]
    ranked = rag_service._rerank_results(query, items, k)

    rng = f" / 期間 {since}〜{until}{'（自動）' if auto else ''}" if (since or until) else ""
    lines = [f"query: {query}", f"（canonical {sum(1 for r in rows if r[0]=='canonical')}件 + "
             f"episodic {sum(1 for r in rows if r[0]=='episodic')}件 / BM25 {fts_added}件{rng} → "
             f"候補{len(items)}件を rerank）"]
    for r in ranked:
        s = float(r.get("rerank_score", 0.0))
        tag = "★" if s >= 0.20 else ("・" if s >= 0.05 else "△")
        lines.append(f"{tag} {s:.3f}  {r.get('file_path','')}")
        lines.append(f"     {r.get('content','')[:170]}")
    return {"content": [{"type": "text", "text": "\n".join(lines)}]}

_CANON_CACHE: Dict[str, Any] = {"mtime": 0.0, "rows": []}


def register_rag_tools(server, rag_service: RAGService):
    """
    RAG関連ツールをMCPサーバーに登録します。

    Args:
        server: MCPサーバーのインスタンス
        rag_service: RAGサービスのインスタンス
    """
    # 検索ツールの登録
    server.register_tool(
        name="search",
        description="ハイブリッド検索（ベクトル + キーワード、rerank）を行います。既定は構造化JSON返却、scopeで通常文書/セッションログ/両方を選べます",
        input_schema={
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "検索クエリ",
                },
                "limit": {
                    "type": "integer",
                    "description": "返す結果の数（デフォルト: 5）",
                    "default": 5,
                },
                "with_context": {
                    "type": "boolean",
                    "description": "前後のチャンクも取得するかどうか（デフォルト: true）",
                    "default": True,
                },
                "context_size": {
                    "type": "integer",
                    "description": "前後に取得するチャンク数（デフォルト: 1）",
                    "default": 1,
                },
                "full_document": {
                    "type": "boolean",
                    "description": "ドキュメント全体を取得するかどうか（デフォルト: false）",
                    "default": False,
                },
                "compact": {
                    "type": "boolean",
                    "description": "各ヒット300字＋スコア＋出典パスの簡潔出力（前後文脈は付けない。デフォルト: true）",
                    "default": True,
                },
                "path": {
                    "type": "string",
                    "description": "元パス/処理済みパスの部分一致フィルタ（例: Infrastructure_OS）",
                },
                "max_per_file": {
                    "type": "integer",
                    "description": "同一ファイルから返す最大ヒット数（デフォルト: 2、0=無制限）",
                    "default": 2,
                },
                "response_format": {
                    "type": "string",
                    "enum": ["json", "text"],
                    "description": "返却形式。json=構造化JSON（既定、contentはチャンク全文）、text=従来のコンパクト/詳細テキスト",
                    "default": "json",
                },
                "scope": {
                    "type": "string",
                    "enum": ["docs", "sessions", "both"],
                    "description": "検索対象。docs=通常文書(ragdb,既定)、sessions=会話ログ(ragdb_sessions)、both=両方を統合してrerankスコア順",
                    "default": "docs",
                },
            },
            "required": ["query"],
        },
        handler=lambda params: search_handler(params, rag_service),
    )

    # canonical（Mnemosyne）検索ツールの登録 — 常駐 reranker を再利用する
    server.register_tool(
        name="canon_search",
        description="Mnemosyne の canonical facts を reranker の確信度付きで検索します",
        input_schema={
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "検索クエリ（言い換えた自然文でよい）"},
                "k": {"type": "integer", "description": "返す件数（デフォルト: 3）", "default": 3},
            },
            "required": ["query"],
        },
        handler=lambda params: canon_search_handler(params, rag_service),
    )

    # canonical + episodic をマージして rerank するツール
    server.register_tool(
        name="memory_search",
        description="Mnemosyne の canonical と episodic をまとめて検索し、reranker で順位付けします",
        input_schema={
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "検索クエリ（言い換えた自然文でよい）"},
                "k": {"type": "integer", "description": "返す件数（デフォルト: 5）", "default": 5},
                "per_source": {"type": "integer", "description": "層ごとの候補数（デフォルト: 20）", "default": 20},
                "days": {"type": "integer", "description": "直近N日に限定（例: 7）"},
                "since": {"type": "string", "description": "開始日 YYYY-MM-DD"},
                "until": {"type": "string", "description": "終了日 YYYY-MM-DD"},
            },
            "required": ["query"],
        },
        handler=lambda params: memory_search_handler(params, rag_service),
    )

    # ドキュメント数取得ツールの登録
    server.register_tool(
        name="get_document_count",
        description="インデックス内のドキュメント数を取得します",
        input_schema={
            "type": "object",
            "properties": {},
            "required": [],
        },
        handler=lambda params: get_document_count_handler(params, rag_service),
    )


_SESSIONS_LOCK = threading.Lock()


def _get_sessions_service(rag_service: RAGService) -> RAGService:
    """会話ログ索引（別DB ragdb_sessions）への検索サービスを遅延生成する。"""
    svc = getattr(rag_service, "_sessions_service", None)
    if svc is not None:
        return svc
    with _SESSIONS_LOCK:
        svc = getattr(rag_service, "_sessions_service", None)
        if svc is None:
            params = dict(rag_service.vector_database.connection_params)
            params["database"] = os.getenv("POSTGRES_SESSIONS_DB", "ragdb_sessions")
            svc = RAGService(
                rag_service.document_processor, rag_service.embedding_generator,
                VectorDatabase(params), initialize=False,
            )
            rag_service._sessions_service = svc
    return svc


def _json_search_payload(query: str, results: list, scope: str, warnings: list) -> Dict[str, Any]:
    def num(v):
        return round(float(v), 6) if isinstance(v, (int, float)) else None

    items = []
    for i, r in enumerate(results, 1):
        md = r.get("metadata") or {}
        if isinstance(md, str):
            try:
                md = json.loads(md)
            except Exception:
                md = {}
        items.append({
            "rank": i,
            "corpus": r.get("corpus", "docs"),
            "document_id": r.get("document_id"),
            "file": os.path.basename(r.get("file_path") or ""),
            "file_path": r.get("file_path"),
            "source": r.get("original_file_path") or md.get("original_file_path") or "",
            "heading": r.get("heading") or md.get("heading") or "",
            "chunk_index": r.get("chunk_index"),
            "is_context": bool(r.get("is_context", False)),
            "is_full_document": bool(r.get("is_full_document", False)),
            "similarity": num(r.get("similarity")),
            "rerank_score": num(r.get("rerank_score")),
            "rrf_score": num(r.get("rrf_score")),
            "keyword_score": num(r.get("keyword_score")),
            "vector_rank": r.get("vector_rank"),
            "keyword_rank": r.get("keyword_rank"),
            "content": r.get("content") or "",
        })
    payload: Dict[str, Any] = {"query": query, "scope": scope, "count": len(items), "results": items}
    if warnings:
        payload["warnings"] = warnings
    return payload


def search_handler(params: Dict[str, Any], rag_service: RAGService) -> Dict[str, Any]:
    """
    ベクトル検索を行うハンドラ関数

    Args:
        params: パラメータ
            - query: 検索クエリ
            - limit: 返す結果の数（デフォルト: 5）
            - with_context: 前後のチャンクも取得するかどうか（デフォルト: true）
            - context_size: 前後に取得するチャンク数（デフォルト: 1）
            - full_document: ドキュメント全体を取得するかどうか（デフォルト: false）
        rag_service: RAGサービスのインスタンス

    Returns:
        検索結果
    """
    query = _nfkc(params.get("query") or "")
    limit = params.get("limit", 5)
    with_context = params.get("with_context", True)
    context_size = params.get("context_size", 1)
    full_document = params.get("full_document", False)
    compact = params.get("compact", True)
    path = params.get("path")
    try:
        max_per_file = int(params.get("max_per_file", 2))
    except (TypeError, ValueError):
        max_per_file = 2
    response_format = str(params.get("response_format") or "json").lower()
    scope = str(params.get("scope") or "docs").lower()

    if response_format not in ("json", "text") or scope not in ("docs", "sessions", "both"):
        return {"content": [{"type": "text", "text": "エラー: response_formatはjson/text、scopeはdocs/sessions/bothを指定してください"}], "isError": True}

    if not query:
        return {
            "content": [
                {
                    "type": "text",
                    "text": "エラー: 検索クエリが指定されていません",
                }
            ],
            "isError": True,
        }

    # text の compact は本文だけを軽く返すので前後文脈は取得しない。
    # json は既定でヒットのみ、with_context を明示したときだけ前後文脈も含める。
    if response_format == "text":
        with_context = with_context and not compact
    else:
        with_context = bool(params.get("with_context", False))

    try:
        results: list = []
        warnings: list = []
        if scope in ("docs", "both"):
            doc_count = rag_service.get_document_count()
            if doc_count == 0 and scope == "docs":
                return {
                    "content": [
                        {
                            "type": "text",
                            "text": "インデックスにドキュメントが存在しません。CLIコマンド `python -m src.cli index` を使用してドキュメントをインデックス化してください。",
                        }
                    ],
                    "isError": True,
                }
            if doc_count > 0:
                dres = rag_service.search(
                    query, limit, with_context, context_size, full_document,
                    path=path, max_per_file=max_per_file,
                )
                for r in dres:
                    r["corpus"] = "docs"
                results.extend(dres)
        if scope in ("sessions", "both"):
            try:
                ss = _get_sessions_service(rag_service)
                sres = ss.search(
                    query, limit, with_context, context_size, full_document,
                    path=path, max_per_file=max_per_file,
                )
                for r in sres:
                    r["corpus"] = "sessions"
                results.extend(sres)
            except Exception as e:
                if scope == "sessions":
                    raise
                warnings.append(f"sessions検索に失敗（docsのみ返却）: {e}")

        if scope == "both" and results:
            def _sort_score(r):
                rr = r.get("rerank_score")
                return rr if isinstance(rr, (int, float)) else (r.get("similarity") or 0.0)
            results.sort(key=_sort_score, reverse=True)
            results = RAGService._diversify(results, limit, max_per_file)

        if not results:
            if response_format == "json":
                payload = _json_search_payload(query, [], scope, warnings)
                return {"content": [{"type": "text", "text": json.dumps(payload, ensure_ascii=False)}]}
            return {
                "content": [
                    {
                        "type": "text",
                        "text": f"クエリ '{query}' に一致する結果が見つかりませんでした",
                    }
                ]
            }

        if response_format == "json":
            payload = _json_search_payload(query, results, scope, warnings)
            return {"content": [{"type": "text", "text": json.dumps(payload, ensure_ascii=False)}]}

        if compact:
            # compact モードの出力（1件300字・スコア付き）
            lines = [f"クエリ '{query}' の検索結果（{len(results)} 件・compact）:"]
            for i, r in enumerate(results, 1):
                fn = os.path.basename(r["file_path"])
                sim = (r.get("similarity") or 0) * 100
                rr = r.get("rerank_score")
                rr_s = f" rerank={rr:.3f}" if isinstance(rr, (int, float)) else ""
                md = r.get("metadata") or {}
                if isinstance(md, str):
                    import json as _json
                    try:
                        md = _json.loads(md)
                    except Exception:
                        md = {}
                src = r.get("original_file_path") or md.get("original_file_path") or ""
                hd = r.get("heading") or md.get("heading") or ""
                body = " ".join((r.get("content") or "").split())[:300]
                extra = []
                if src:
                    extra.append(f"source: {src}")
                if hd:
                    extra.append(f"heading: {hd}")
                first = f"[{i}] {fn} (chunk {r['chunk_index']}, sim {sim:.1f}%{rr_s})"
                lines.append(first + ("\n" + "\n".join(extra) if extra else "") + f"\n{body}")
            return {"content": [{"type": "text", "text": "\n\n".join(lines)}]}

        # 結果をファイルごとにグループ化
        file_groups = {}
        for result in results:
            file_path = result["file_path"]
            if file_path not in file_groups:
                file_groups[file_path] = []
            file_groups[file_path].append(result)

        # 各グループ内でチャンクインデックスでソート
        for file_path in file_groups:
            file_groups[file_path].sort(key=lambda x: x["chunk_index"])

        # 結果を整形
        content_items = [
            {
                "type": "text",
                "text": f"クエリ '{query}' の検索結果（{len(results)} 件）:",
            }
        ]

        # ファイルごとに結果を表示
        for i, (file_path, group) in enumerate(file_groups.items()):
            file_name = os.path.basename(file_path)

            # ファイルヘッダー（元のソースパスも付ける）
            first_r = group[0]
            fmd = first_r.get("metadata") or {}
            if isinstance(fmd, str):
                import json as _json
                try:
                    fmd = _json.loads(fmd)
                except Exception:
                    fmd = {}
            orig = first_r.get("original_file_path") or fmd.get("original_file_path") or ""
            header = f"\n[{i + 1}] ファイル: {file_name}"
            if orig:
                header += f" ({orig})"
            content_items.append({"type": "text", "text": header})

            # 各チャンクを表示
            for j, result in enumerate(group):
                similarity_percent = result.get("similarity", 0) * 100
                is_context = result.get("is_context", False)
                is_full_document = result.get("is_full_document", False)

                rr = result.get("rerank_score")
                rr_s = f", rerank={rr:.3f}" if isinstance(rr, (int, float)) else ""

                # 全文ドキュメント、コンテキストチャンク、検索ヒットチャンクで表示を変える
                if is_full_document:
                    content_items.append(
                        {
                            "type": "text",
                            "text": f"\n+++ ドキュメント全文（チャンク {result['chunk_index']}) +++\n{result['content']}",
                        }
                    )
                elif is_context:
                    content_items.append(
                        {
                            "type": "text",
                            "text": f"\n--- 前後のコンテキスト（チャンク {result['chunk_index']}) ---\n{result['content']}",
                        }
                    )
                else:
                    content_items.append(
                        {
                            "type": "text",
                            "text": f"\n=== 検索ヒット（チャンク {result['chunk_index']}, 類似度: {similarity_percent:.2f}%{rr_s}） ===\n{result['content']}",
                        }
                    )

        return {"content": content_items}

    except Exception as e:
        return {
            "content": [
                {
                    "type": "text",
                    "text": f"検索中にエラーが発生しました: {str(e)}",
                }
            ],
            "isError": True,
        }


def get_document_count_handler(params: Dict[str, Any], rag_service: RAGService) -> Dict[str, Any]:
    """
    インデックス内のドキュメント数を取得するハンドラ関数

    Args:
        params: パラメータ（未使用）
        rag_service: RAGサービスのインスタンス

    Returns:
        ドキュメント数
    """
    try:
        # ドキュメント数を取得
        count = rag_service.get_document_count()

        return {
            "content": [
                {
                    "type": "text",
                    "text": f"インデックス内のドキュメント数: {count}",
                }
            ]
        }

    except Exception as e:
        return {
            "content": [
                {
                    "type": "text",
                    "text": f"ドキュメント数の取得中にエラーが発生しました: {str(e)}",
                }
            ],
            "isError": True,
        }


def create_rag_service_from_env() -> RAGService:
    """
    環境変数からRAGサービスを作成します。

    Returns:
        RAGサービスのインスタンス
    """
    # 環境変数から接続情報を取得
    postgres_host = os.environ.get("POSTGRES_HOST", "localhost")
    postgres_port = os.environ.get("POSTGRES_PORT", "5432")
    postgres_user = os.environ.get("POSTGRES_USER", "postgres")
    postgres_password = os.environ.get("POSTGRES_PASSWORD", "password")
    postgres_db = os.environ.get("POSTGRES_DB", "ragdb")

    embedding_model = os.environ.get("EMBEDDING_MODEL", "intfloat/multilingual-e5-large")

    # コンポーネントの作成
    document_processor = DocumentProcessor()
    embedding_generator = EmbeddingGenerator(model_name=embedding_model)
    vector_database = VectorDatabase(
        {
            "host": postgres_host,
            "port": postgres_port,
            "user": postgres_user,
            "password": postgres_password,
            "database": postgres_db,
        }
    )

    # RAGサービスの作成
    rag_service = RAGService(document_processor, embedding_generator, vector_database)

    return rag_service
