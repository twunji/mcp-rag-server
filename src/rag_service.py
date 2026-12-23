"""
RAGサービスモジュール

ドキュメント処理、エンベディング生成、ベクトルデータベースを統合して、
インデックス化と検索の機能を提供します。
"""

import torch
import os
import time
import hashlib
import json
import logging
import threading
from collections import OrderedDict
from typing import List, Dict, Any

from .document_processor import DocumentProcessor
from .embedding_generator import EmbeddingGenerator
from .vector_database import VectorDatabase


class RAGService:
    """
    RAGサービスクラス

    ドキュメント処理、エンベディング生成、ベクトルデータベースを統合して、
    インデックス化と検索の機能を提供します。

    Attributes:
        document_processor: ドキュメント処理クラスのインスタンス
        embedding_generator: エンベディング生成クラスのインスタンス
        vector_database: ベクトルデータベースクラスのインスタンス
        logger: ロガー
    """

    def __init__(
        self, document_processor: DocumentProcessor, embedding_generator: EmbeddingGenerator, vector_database: VectorDatabase,
        initialize: bool = True,
    ):
        """
        RAGServiceのコンストラクタ

        Args:
            document_processor: ドキュメント処理クラスのインスタンス
            embedding_generator: エンベディング生成クラスのインスタンス
            vector_database: ベクトルデータベースクラスのインスタンス
        """
        # ロガーの設定
        self.logger = logging.getLogger("rag_service")
        self.logger.setLevel(logging.INFO)

        # コンポーネントの設定
        self.document_processor = document_processor
        self.embedding_generator = embedding_generator
        self.vector_database = vector_database

        # データベースの初期化（2つ目の索引など、既存DBへ遅延接続する場合は省略）
        if initialize:
            try:
                self.vector_database.initialize_database()
            except Exception as e:
                self.logger.error(f"データベースの初期化に失敗しました: {str(e)}")
                raise

    def index_documents(
        self,
        source_dir: str,
        processed_dir: str = None,
        chunk_size: int = 500,
        chunk_overlap: int = 100,
        incremental: bool = False,
    ) -> Dict[str, Any]:
        """
        ディレクトリ内のファイルをインデックス化します。

        Args:
            source_dir: インデックス化するファイルが含まれるディレクトリのパス
            processed_dir: 処理済みファイルを保存するディレクトリのパス（指定がない場合はdata/processed）
            chunk_size: チャンクサイズ（文字数）
            chunk_overlap: チャンク間のオーバーラップ（文字数）
            incremental: 差分のみをインデックス化するかどうか

        Returns:
            インデックス化の結果
                - document_count: インデックス化されたドキュメント数
                - processing_time: 処理時間（秒）
                - success: 成功したかどうか
                - error: エラーメッセージ（エラーが発生した場合）
        """
        start_time = time.time()
        document_count = 0

        # 処理済みディレクトリのデフォルト値
        if processed_dir is None:
            processed_dir = "data/processed"

        try:
            # ディレクトリ内のファイルを処理
            if incremental:
                self.logger.info(f"ディレクトリ '{source_dir}' 内の差分ファイルをインデックス化しています...")
            else:
                self.logger.info(f"ディレクトリ '{source_dir}' 内のファイルをインデックス化しています...")

            chunks = self.document_processor.process_directory(
                source_dir, processed_dir, chunk_size, chunk_overlap, incremental
            )

            if not chunks:
                self.logger.warning(f"ディレクトリ '{source_dir}' 内に処理可能なファイルが見つかりませんでした")
                return {
                    "document_count": 0,
                    "processing_time": time.time() - start_time,
                    "success": True,
                    "message": f"ディレクトリ '{source_dir}' 内に処理可能なファイルが見つかりませんでした",
                }

            # チャンクのコンテンツからエンベディングを生成
            self.logger.info(f"{len(chunks)} チャンクのエンベディングを生成しています...")
            texts = [chunk["content"] for chunk in chunks]
            embeddings = self.embedding_generator.generate_embeddings(texts)

            # ドキュメントをデータベースに挿入
            self.logger.info(f"{len(chunks)} チャンクをデータベースに挿入しています...")
            documents = []
            for i, chunk in enumerate(chunks):
                documents.append(
                    {
                        "document_id": chunk["document_id"],
                        "content": chunk["content"],
                        "file_path": chunk["file_path"],
                        "chunk_index": chunk["chunk_index"],
                        "embedding": embeddings[i],
                        "metadata": {
                            "file_name": os.path.basename(chunk["file_path"]),
                            "directory": os.path.dirname(chunk["file_path"]),
                            "original_file_path": chunk.get("original_file_path", ""),
                            "directory_suffix": chunk.get("metadata", {}).get("directory_suffix", ""),
                            "heading": chunk.get("metadata", {}).get("heading", ""),
                        },
                    }
                )

            # minimal: 既出の内容ハッシュ（md5）を持つチャンクは挿入しない = 索引時の重複除去。
            # ミラーや双子ファイルのように「同一内容が別ファイルで再登場」しても二重索引しない。
            # 限界: 内容が変わったチャンクが別ファイルの既存内容と一致した場合は行が更新されず古い内容が残る（再登場は稀）
            existing_hashes = self.vector_database.get_existing_content_hashes()
            seen_hashes = set()
            unique_documents = []
            for doc in documents:
                content_hash = hashlib.md5(doc["content"].encode("utf-8")).hexdigest()
                if content_hash in existing_hashes or content_hash in seen_hashes:
                    continue
                seen_hashes.add(content_hash)
                unique_documents.append(doc)
            if len(unique_documents) != len(documents):
                self.logger.info(f"内容重複 {len(documents) - len(unique_documents)} チャンクをスキップしました")
            documents = unique_documents

            self.vector_database.batch_insert_documents(documents)
            document_count = len(documents)

            processing_time = time.time() - start_time
            self.logger.info(f"インデックス化が完了しました（{document_count} ドキュメント、{processing_time:.2f} 秒）")

            return {
                "document_count": document_count,
                "processing_time": processing_time,
                "success": True,
                "message": f"{document_count} ドキュメントをインデックス化しました",
            }

        except Exception as e:
            processing_time = time.time() - start_time
            self.logger.error(f"インデックス化中にエラーが発生しました: {str(e)}")

            return {"document_count": document_count, "processing_time": processing_time, "success": False, "error": str(e)}

    # ===== 2026-11-11: クエリ結果キャッシュ（同一クエリの再検索を高速化） =====
    _CACHE: "OrderedDict[tuple, tuple]" = OrderedDict()
    _CACHE_LOCK = threading.Lock()

    def search(self, query: str, limit: int = 5, with_context: bool = False,
               context_size: int = 1, full_document: bool = False,
               path: str | None = None, max_per_file: int = 2) -> List[Dict[str, Any]]:
        """キャッシュ付き検索。同一条件の再検索は TTL 内なら即答する。"""
        ttl = float(os.getenv("RAG_CACHE_TTL", "300") or 0)
        key = (self.vector_database.connection_params.get("database", ""), query, limit,
               with_context, context_size, full_document, path or "",
               max_per_file, os.getenv("RERANK_CANDIDATES", ""), os.getenv("RERANK_TEXT_CHARS", ""),
               os.getenv("RAG_HYBRID_ENABLED", "1"))
        if ttl > 0:
            now = time.time()
            with self._CACHE_LOCK:
                hit = self._CACHE.get(key)
                if hit and now - hit[0] <= ttl:
                    self._CACHE.move_to_end(key)
                    self.logger.info(f"cache hit: {query[:40]}")
                    return [dict(r) for r in hit[1]]
                if hit:
                    self._CACHE.pop(key, None)
        res = self._search_impl(query, limit=limit, with_context=with_context,
                                context_size=context_size, full_document=full_document,
                                path=path, max_per_file=max_per_file)
        if ttl > 0 and res is not None:
            maxn = int(os.getenv("RAG_CACHE_MAX", "256") or 256)
            with self._CACHE_LOCK:
                self._CACHE[key] = (time.time(), [dict(r) for r in res])
                self._CACHE.move_to_end(key)
                while len(self._CACHE) > maxn:
                    self._CACHE.popitem(last=False)
        return res

    @staticmethod
    def _annotate_result(r: Dict[str, Any]) -> Dict[str, Any]:
        md = r.get("metadata") or {}
        if isinstance(md, str):
            try:
                md = json.loads(md)
            except json.JSONDecodeError:
                md = {}
        r["metadata"] = md
        if not r.get("original_file_path"):
            r["original_file_path"] = md.get("original_file_path") or ""
        if not r.get("heading"):
            r["heading"] = md.get("heading") or ""
        return r

    @staticmethod
    def _diversify(rows: list, limit: int, max_per_file: int) -> list:
        if max_per_file <= 0:
            return rows[:limit]
        out, counts = [], {}
        for r in rows:
            fp = r.get("file_path") or ""
            if counts.get(fp, 0) >= max_per_file:
                continue
            out.append(r)
            counts[fp] = counts.get(fp, 0) + 1
            if len(out) >= limit:
                break
        return out

    def _search_impl(
        self, query: str, limit: int = 5, with_context: bool = False, context_size: int = 1,
        full_document: bool = False, path: str | None = None, max_per_file: int = 2,
    ) -> List[Dict[str, Any]]:
        """
        ハイブリッド検索（ベクトル + キーワード、RRF 融合）と rerank を行います。

        Args:
            query: 検索クエリ
            limit: 返す結果の数（デフォルト: 5）
            with_context: 前後のチャンクも取得するかどうか（デフォルト: False）
            context_size: 前後に取得するチャンク数（デフォルト: 1）
            full_document: ドキュメント全体を取得するかどうか（デフォルト: False）
            path: パスの部分一致フィルタ
            max_per_file: 同一ファイルから返すヒット数の上限（0 = 無制限）

        Returns:
            検索結果のリスト（関連度順）
        """
        try:
            t0 = time.time()
            # クエリからエンベディングを生成
            self.logger.info(f"クエリ '{query}' のエンベディングを生成しています...")
            query_embedding = self.embedding_generator.generate_search_embedding(query)

            # ベクトル検索（reranker 有効時は候補を多めに取ってから再順位）
            _cand = int(os.getenv("RERANK_CANDIDATES", "0") or 0)
            _fetch = _cand if _cand > limit else limit
            self.logger.info(f"クエリ '{query}' でベクトル検索を実行しています... (fetch={_fetch})")
            vec_results = self.vector_database.search(query_embedding, _fetch, path_contains=path)
            results = vec_results

            # キーワード検索（pg_trgm/ILIKE）を RRF で融合する
            hybrid = os.getenv("RAG_HYBRID_ENABLED", "1").lower() not in ("0", "false", "off", "no")
            if hybrid:
                try:
                    kw_limit = int(os.getenv("RAG_KEYWORD_CANDIDATES", str(max(20, _fetch))) or 20)
                    kw_results = self.vector_database.keyword_search(query, kw_limit, path_contains=path)
                except Exception as e:
                    self.logger.warning(f"キーワード検索に失敗（ベクトルのみで続行）: {e}")
                    kw_results = []
                if kw_results:
                    k = int(os.getenv("RAG_RRF_K", "60") or 60)
                    fused: Dict[str, Dict[str, Any]] = {}
                    for rank, r in enumerate(vec_results):
                        d = dict(r)
                        d["rrf_score"] = 1.0 / (k + rank + 1)
                        d["vector_rank"] = rank + 1
                        fused[d["document_id"]] = d
                    for rank, r in enumerate(kw_results):
                        rr = 1.0 / (k + rank + 1)
                        did = r["document_id"]
                        if did in fused:
                            fused[did]["rrf_score"] += rr
                            fused[did]["keyword_rank"] = rank + 1
                            fused[did]["keyword_score"] = r.get("keyword_score")
                        else:
                            d = dict(r)
                            d["rrf_score"] = rr
                            d["keyword_rank"] = rank + 1
                            d["similarity"] = None
                            fused[did] = d
                    merged = sorted(fused.values(), key=lambda x: x["rrf_score"], reverse=True)
                    keep = _cand if _cand > limit else max(_fetch, limit)
                    results = merged[:max(keep, limit)]
                    self.logger.info(
                        f"ハイブリッド融合: vec={len(vec_results)} kw={len(kw_results)} merged={len(merged)} keep={len(results)}"
                    )

            if _cand > limit:
                pool = min(len(results), max(limit * max(1, max_per_file), limit) * 2)
                ranked = self._rerank_results(query, results, pool)
            else:
                ranked = sorted(results, key=lambda x: x.get("similarity") or 0.0, reverse=True)[: max(limit, 1) * 4]
            results = self._diversify(ranked, limit, max_per_file)
            results = [self._annotate_result(dict(r)) for r in results]
            self.logger.info(f"検索完了: {len(results)} 件 ({int((time.time() - t0) * 1000)} ms)")

            # 前後のチャンクも取得する場合
            if with_context and context_size > 0:
                context_results = []
                processed_files = set()  # 処理済みのファイルとチャンクの組み合わせを記録

                for result in results:
                    file_path = result["file_path"]
                    chunk_index = result["chunk_index"]
                    file_chunk_key = f"{file_path}_{chunk_index}"

                    # 既に処理済みのファイルとチャンクの組み合わせはスキップ
                    if file_chunk_key in processed_files:
                        continue

                    processed_files.add(file_chunk_key)

                    # 前後のチャンクを取得
                    adjacent_chunks = self.vector_database.get_adjacent_chunks(file_path, chunk_index, context_size)
                    context_results.extend(adjacent_chunks)

                # 結果をマージ
                all_results = results.copy()

                # 重複を避けるために、既に結果に含まれているドキュメントIDを記録
                existing_doc_ids = {result["document_id"] for result in all_results}

                # 重複していないコンテキストチャンクのみを追加
                for context in context_results:
                    if context["document_id"] not in existing_doc_ids:
                        all_results.append(context)
                        existing_doc_ids.add(context["document_id"])

                # ファイルパスとチャンクインデックスでソート
                all_results.sort(key=lambda x: (x["file_path"], x["chunk_index"]))

                self.logger.info(f"検索結果（コンテキスト含む）: {len(all_results)} 件")

                # ドキュメント全体を取得する場合
                if full_document:
                    full_doc_results = []
                    processed_files = set()  # 処理済みのファイルを記録

                    # 検索結果に含まれるファイルの全文を取得
                    for result in all_results:
                        file_path = result["file_path"]

                        # 既に処理済みのファイルはスキップ
                        if file_path in processed_files:
                            continue

                        processed_files.add(file_path)

                        # ファイルの全文を取得
                        full_doc_chunks = self.vector_database.get_document_by_file_path(file_path)
                        full_doc_results.extend(full_doc_chunks)

                    # 結果をマージ
                    merged_results = all_results.copy()

                    # 重複を避けるために、既に結果に含まれているドキュメントIDを記録
                    existing_doc_ids = {result["document_id"] for result in merged_results}

                    # 重複していない全文チャンクのみを追加
                    for doc_chunk in full_doc_results:
                        if doc_chunk["document_id"] not in existing_doc_ids:
                            merged_results.append(doc_chunk)
                            existing_doc_ids.add(doc_chunk["document_id"])

                    # ファイルパスとチャンクインデックスでソート
                    merged_results.sort(key=lambda x: (x["file_path"], x["chunk_index"]))

                    self.logger.info(f"検索結果（全文含む）: {len(merged_results)} 件")
                    return merged_results
                else:
                    return all_results
            else:
                # ドキュメント全体を取得する場合
                if full_document:
                    full_doc_results = []
                    processed_files = set()  # 処理済みのファイルを記録

                    # 検索結果に含まれるファイルの全文を取得
                    for result in results:
                        file_path = result["file_path"]

                        # 既に処理済みのファイルはスキップ
                        if file_path in processed_files:
                            continue

                        processed_files.add(file_path)

                        # ファイルの全文を取得
                        full_doc_chunks = self.vector_database.get_document_by_file_path(file_path)
                        full_doc_results.extend(full_doc_chunks)

                    # 結果をマージ
                    merged_results = results.copy()

                    # 重複を避けるために、既に結果に含まれているドキュメントIDを記録
                    existing_doc_ids = {result["document_id"] for result in merged_results}

                    # 重複していない全文チャンクのみを追加
                    for doc_chunk in full_doc_results:
                        if doc_chunk["document_id"] not in existing_doc_ids:
                            merged_results.append(doc_chunk)
                            existing_doc_ids.add(doc_chunk["document_id"])

                    # ファイルパスとチャンクインデックスでソート
                    merged_results.sort(key=lambda x: (x["file_path"], x["chunk_index"]))

                    self.logger.info(f"検索結果（全文含む）: {len(merged_results)} 件")
                    return merged_results
                else:
                    self.logger.info(f"検索結果: {len(results)} 件")
                    return results

        except Exception as e:
            self.logger.error(f"検索中にエラーが発生しました: {str(e)}")
            raise

    def clear_index(self) -> Dict[str, Any]:
        """
        インデックスをクリアします。

        Returns:
            クリアの結果
                - deleted_count: 削除されたドキュメント数
                - success: 成功したかどうか
                - error: エラーメッセージ（エラーが発生した場合）
        """
        try:
            # データベースをクリア
            self.logger.info("インデックスをクリアしています...")
            deleted_count = self.vector_database.clear_database()

            self.logger.info(f"インデックスをクリアしました（{deleted_count} ドキュメントを削除）")
            return {"deleted_count": deleted_count, "success": True, "message": f"{deleted_count} ドキュメントを削除しました"}

        except Exception as e:
            self.logger.error(f"インデックスのクリア中にエラーが発生しました: {str(e)}")

            return {"deleted_count": 0, "success": False, "error": str(e)}

    def get_document_count(self) -> int:
        """
        インデックス内のドキュメント数を取得します。

        Returns:
            ドキュメント数
        """
        try:
            # ドキュメント数を取得
            count = self.vector_database.get_document_count()
            self.logger.info(f"インデックス内のドキュメント数: {count}")
            return count

        except Exception as e:
            self.logger.error(f"ドキュメント数の取得中にエラーが発生しました: {str(e)}")
            raise

    # --- reranker（後段の再順位付け） -------------------------------------
    _reranker = None

    def _get_reranker(self):
        if self._reranker is None:
            from sentence_transformers import CrossEncoder
            name = os.getenv("RERANK_MODEL", "cl-nagoya/ruri-v3-reranker-310m")
            dev = os.getenv("RERANK_DEVICE", "cuda")
            self.logger.info(f"reranker を読み込みます: {name} ({dev})")
            try:
                if dev == "cpu":
                    # CPU で float16 を渡すと演算が極端に遅くなる（2026-11-26 実測: 1クエリで数分）。
                    # CPU では float32 のまま使う。
                    self._reranker = CrossEncoder(name, device="cpu")
                else:
                    self._reranker = CrossEncoder(name, device=dev, model_kwargs={"torch_dtype": torch.float16})
            except Exception as e:
                self.logger.warning(f"reranker の GPU ロードに失敗、CPU にフォールバック: {e}")
                self._reranker = CrossEncoder(name, device="cpu")
        return self._reranker

    def _rerank_results(self, query: str, rows: list, limit: int) -> list:
        """候補を (query, chunk) の cross-encoder スコアで並べ替えて上位 limit 件を返す。"""
        if not rows:
            return rows
        try:
            ce = self._get_reranker()
            cap = int(os.getenv("RERANK_TEXT_CHARS", "1200"))
            pairs = [(query, (r.get("content") or "")[:cap]) for r in rows]
            scores = ce.predict(pairs, batch_size=int(os.getenv("RERANK_BATCH", "16")))
            order = sorted(range(len(rows)), key=lambda i: -float(scores[i]))
            out = []
            for i in order[:limit]:
                r = dict(rows[i])
                r["rerank_score"] = float(scores[i])
                out.append(r)
            return out
        except Exception as e:
            self.logger.warning(f"rerank 失敗（元の順序を返します）: {e}")
            return rows[:limit]
