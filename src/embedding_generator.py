"""
エンベディング生成モジュール

テキストからエンベディングを生成します。
"""

import logging
import os
from typing import List
from sentence_transformers import SentenceTransformer
from dotenv import load_dotenv

# .envの読み込み
load_dotenv()


class EmbeddingGenerator:
    """
    エンベディング生成クラス

    テキストからエンベディングを生成します。

    Attributes:
        model: SentenceTransformerモデル
        logger: ロガー
    """

    def __init__(self, model_name: str = None):
        """
        EmbeddingGeneratorのコンストラクタ

        Args:
            model_name: 使用するモデル名（.env優先）
        """
        # .envから設定を取得
        self.model_name = os.getenv("EMBEDDING_MODEL", "intfloat/multilingual-e5-large")
        self.prefix_query = os.getenv("EMBEDDING_PREFIX_QUERY", "")
        self.prefix_embedding = os.getenv("EMBEDDING_PREFIX_EMBEDDING", "")

        # ロガーの設定
        self.logger = logging.getLogger("embedding_generator")
        self.logger.setLevel(logging.INFO)

        # モデルの読み込み
        self.logger.info(f"モデル '{self.model_name}' を読み込んでいます...")
        try:
            import torch

            # GPUが利用可能ならCUDA、FP16を使用（メモリ節約のため）
            self.device = os.getenv("EMBEDDING_DEVICE") or ("cuda" if torch.cuda.is_available() else "cpu")
            self.logger.info(f"エンベディングモデル '{self.model_name}' を {self.device} で実行します（遅延ロード）")
            # MCP の接続タイムアウトを避けるため、モデルのロードは初回リクエストまで遅延する
            self.model = None
        except Exception as e:
            self.logger.error(f"エンベディングの初期化に失敗しました: {str(e)}")
            raise

    def _ensure_model(self):
        """初回利用時にモデルをロードする（GPU ロードに時間がかかるため遅延化）。"""
        if getattr(self, "model", None) is not None:
            return
        import torch
        self.logger.info(f"モデル '{self.model_name}' を読み込んでいます（遅延）...")
        if self.device == "cuda":
            self.model = SentenceTransformer(
                self.model_name, device=self.device, model_kwargs={"torch_dtype": torch.float16})
        else:
            self.model = SentenceTransformer(self.model_name, device=self.device)
        self.logger.info(f"モデル '{self.model_name}' を読み込みました")

    def _add_prefix(self, text: str, prefix: str) -> str:
        """
        テキストに適切なプレフィックスを追加する

        Args:
            text: 元のテキスト
            prefix: 追加するプレフィックス

        Returns:
            プレフィックス付きのテキスト
        """
        if not prefix:
            return text

        # プレフィックスが既に含まれているかチェック（大文字小文字を区別）
        if text.startswith(prefix):
            return text

        return f"{prefix}{text}"

    def generate_embedding(self, text: str) -> List[float]:
        """
        テキストからエンベディングを生成します。

        Args:
            text: エンベディングを生成するテキスト

        Returns:
            エンベディング（浮動小数点数のリスト）
        """
        if not text:
            self.logger.warning("空のテキストからエンベディングを生成しようとしています")
            return []

        try:
            processed_text = self._add_prefix(text, self.prefix_embedding)
            self._ensure_model()
            embedding = self.model.encode(processed_text)
            embedding_list = embedding.tolist()
            self.logger.debug(f"テキスト '{text[:50]}...' のエンベディングを生成しました")
            return embedding_list
        except Exception as e:
            self.logger.error(f"エンベディングの生成中にエラーが発生しました: {str(e)}")
            raise

    def generate_embeddings(self, texts: List[str]) -> List[List[float]]:
        """
        複数のテキストからエンベディングを生成します。

        Args:
            texts: エンベディングを生成するテキストのリスト

        Returns:
            エンベディングのリスト
        """
        if not texts:
            self.logger.warning("空のテキストリストからエンベディングを生成しようとしています")
            return []

        try:
            processed_texts = [self._add_prefix(text, self.prefix_embedding) for text in texts]
            # GPUメモリを考慮しつつ、適度なバッチサイズで効率的にエンコード
            self._ensure_model()
            embeddings = self.model.encode(processed_texts, batch_size=32, show_progress_bar=True)
            embeddings_list = embeddings.tolist()
            self.logger.info(f"{len(texts)} 個のテキストのエンベディングを生成しました")
            return embeddings_list
        except Exception as e:
            self.logger.error(f"エンベディングの生成中にエラーが発生しました: {str(e)}")
            raise

    def generate_search_embedding(self, query: str) -> List[float]:
        """
        検索クエリからエンベディングを生成します。

        Args:
            query: 検索クエリ

        Returns:
            エンベディング（浮動小数点数のリスト）
        """
        if not query:
            self.logger.warning("空のクエリからエンベディングを生成しようとしています")
            return []

        try:
            processed_query = self._add_prefix(query, self.prefix_query)
            self._ensure_model()
            embedding = self.model.encode(processed_query)
            embedding_list = embedding.tolist()
            self.logger.debug(f"クエリ '{query}' のエンベディングを生成しました")
            return embedding_list
        except Exception as e:
            self.logger.error(f"クエリエンベディングの生成中にエラーが発生しました: {str(e)}")
            raise
