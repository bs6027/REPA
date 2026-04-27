"""
bert_embedder.py — Component 2 / Feature Group 1
==================================================
Extracts 768-dim TwHIN-BERT [CLS] embeddings from tweet captions
and computes the brand voice deviation score.

TwHIN-BERT (Twitter/twhin-bert-base) is a BERT model pre-trained
on Twitter's heterogeneous information network — it understands
hashtags, mentions, slang, and brand language natively.

Two modes:
  - LIVE   : loads actual TwHIN-BERT from HuggingFace (requires internet + transformers)
  - OFFLINE : generates deterministic pseudo-embeddings via TF-IDF + SVD
              for development / expo demo without GPU/internet

Brand voice deviation score:
  Cosine distance between a post's embedding and the brand's
  rolling 30-post average embedding. Posts that deviate from
  a brand's usual voice attract more attention (novelty effect).

Usage:
    from features.bert_embedder import BertEmbedder
    embedder = BertEmbedder(mode="offline")   # or "live"
    df = embedder.fit_transform(df)
"""

import os
import logging
import warnings
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

warnings.filterwarnings("ignore")
logger = logging.getLogger("bert_embedder")

BERT_DIM     = 768
OFFLINE_DIM  = 768   # match real BERT dim via SVD
ROLLING_WIN  = 30    # brand voice rolling window (posts)
CACHE_DIR    = "data/processed/embeddings"


class BertEmbedder:
    """
    Generates 768-dim text embeddings and brand voice deviation scores.

    Parameters
    ----------
    mode : "offline" | "live"
        offline — TF-IDF + TruncatedSVD to 768 dims (no GPU, no internet)
        live    — actual TwHIN-BERT from HuggingFace (needs transformers + torch)
    cache : bool
        If True, save/load embeddings from CACHE_DIR to avoid recomputing.
    """

    def __init__(self, mode: str = "offline", cache: bool = True):
        self.mode     = mode
        self.cache    = cache
        self._tfidf   = None
        self._svd     = None
        self._tokenizer = None
        self._model     = None
        self._is_fitted = False

        Path(CACHE_DIR).mkdir(parents=True, exist_ok=True)
        logger.info(f"BertEmbedder initialised | mode={mode}")

    # ── Fit ───────────────────────────────────────────────────────────────────

    def fit(self, texts: list[str]) -> "BertEmbedder":
        """Fit offline TF-IDF + SVD pipeline on corpus. No-op for live mode."""
        if self.mode == "offline":
            logger.info(f"Fitting TF-IDF on {len(texts):,} texts...")
            n_docs  = len(texts)
            min_df  = 2 if n_docs >= 10 else 1
            self._tfidf = TfidfVectorizer(
                max_features   = 30_000,
                ngram_range    = (1, 2),
                sublinear_tf   = True,
                strip_accents  = "unicode",
                analyzer       = "word",
                min_df         = min_df,
            )
            tfidf_matrix = self._tfidf.fit_transform(texts)

            # n_components must be <= n_features (vocabulary size)
            n_features   = tfidf_matrix.shape[1]
            n_components = min(OFFLINE_DIM, n_features - 1)
            logger.info(f"Fitting TruncatedSVD → {n_components} dims (vocab={n_features})...")
            self._svd            = TruncatedSVD(n_components=n_components, random_state=42, n_iter=5)
            self._actual_dim     = n_components
            self._svd.fit(tfidf_matrix)

            explained = self._svd.explained_variance_ratio_.sum()
            logger.info(f"SVD fitted | explained variance: {explained:.3f}")

        elif self.mode == "live":
            self._load_twhin_bert()

        self._is_fitted = True
        return self

    # ── Encode ────────────────────────────────────────────────────────────────

    def encode(self, texts: list[str], batch_size: int = 64) -> np.ndarray:
        """
        Encode a list of texts → np.ndarray of shape (N, 768).
        Handles empty/null texts gracefully (returns zero vector).
        """
        if not self._is_fitted:
            raise RuntimeError("Call fit() before encode().")

        # Clean texts — zero-vector for nulls
        clean = [t.strip() if isinstance(t, str) and t.strip() else "__empty__" for t in texts]

        cache_path = os.path.join(CACHE_DIR, f"embeddings_{self.mode}_{len(texts)}.npy")
        if self.cache and os.path.exists(cache_path):
            logger.info(f"Loading cached embeddings from {cache_path}")
            return np.load(cache_path)

        if self.mode == "offline":
            embeddings = self._encode_offline(clean)
        else:
            embeddings = self._encode_live(clean, batch_size)

        # L2-normalise so cosine similarity = dot product
        embeddings = normalize(embeddings, norm="l2")

        if self.cache:
            np.save(cache_path, embeddings)
            logger.info(f"Embeddings cached → {cache_path}")

        return embeddings

    def _encode_offline(self, texts: list[str]) -> np.ndarray:
        """TF-IDF + SVD projection to 768 dims (zero-padded if vocab < 768)."""
        tfidf_matrix = self._tfidf.transform(texts)
        emb = self._svd.transform(tfidf_matrix).astype(np.float32)
        # Pad to BERT_DIM if vocabulary was too small for full 768-dim SVD
        if emb.shape[1] < BERT_DIM:
            padding = np.zeros((emb.shape[0], BERT_DIM - emb.shape[1]), dtype=np.float32)
            emb = np.hstack([emb, padding])
        return emb

    def _encode_live(self, texts: list[str], batch_size: int) -> np.ndarray:
        """Actual TwHIN-BERT inference via HuggingFace transformers."""
        try:
            import torch
        except ImportError:
            raise ImportError("torch is required for live mode. Install with: pip install torch")

        all_embeddings = []
        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            encoded = self._tokenizer(
                batch,
                padding        = True,
                truncation     = True,
                max_length     = 128,
                return_tensors = "pt",
            )
            with torch.no_grad():
                output = self._model(**encoded)
            # [CLS] token is index 0 of last hidden state
            cls_embeddings = output.last_hidden_state[:, 0, :].numpy()
            all_embeddings.append(cls_embeddings)
            if (i // batch_size) % 10 == 0:
                logger.info(f"  Encoded {min(i + batch_size, len(texts)):,} / {len(texts):,}")

        return np.vstack(all_embeddings).astype(np.float32)

    def _load_twhin_bert(self) -> None:
        """Load TwHIN-BERT tokenizer and model from HuggingFace."""
        try:
            from transformers import AutoTokenizer, AutoModel
            logger.info("Loading TwHIN-BERT from HuggingFace (Twitter/twhin-bert-base)...")
            self._tokenizer = AutoTokenizer.from_pretrained("Twitter/twhin-bert-base")
            self._model     = AutoModel.from_pretrained("Twitter/twhin-bert-base")
            self._model.eval()
            logger.info("TwHIN-BERT loaded ✓")
        except Exception as e:
            logger.error(f"Failed to load TwHIN-BERT: {e}")
            raise

    # ── Brand voice deviation score ───────────────────────────────────────────

    def compute_brand_voice_deviation(
        self,
        df: pd.DataFrame,
        embeddings: np.ndarray,
        brand_col: str = "brand_name",
        window: int = ROLLING_WIN,
    ) -> np.ndarray:
        """
        For each post, compute cosine distance from the brand's rolling
        average embedding over the previous `window` posts.

        Returns np.ndarray of shape (N,) — one deviation score per row.

        Intuition: A brand's posts cluster in embedding space. A post
        that lands far from the cluster is unusual — it breaks the
        audience's expectations and tends to attract more engagement
        (novelty effect). Score range: [0, 1], higher = more unusual.
        """
        logger.info(f"Computing brand voice deviation scores (window={window})...")
        n            = len(df)
        deviations   = np.zeros(n, dtype=np.float32)
        brand_col_v  = df[brand_col].values

        for brand in np.unique(brand_col_v):
            idx = np.where(brand_col_v == brand)[0]  # row indices for this brand

            if len(idx) < 2:
                # Only 1 post for this brand — deviation = 0 (no history)
                continue

            brand_embeds = embeddings[idx]   # shape (K, 768)

            for pos, row_i in enumerate(idx):
                # Rolling window: previous `window` posts only (no lookahead)
                start  = max(0, pos - window)
                if start == pos:
                    # No previous posts yet
                    deviations[row_i] = 0.0
                    continue

                brand_avg = brand_embeds[start:pos].mean(axis=0)
                brand_avg_norm = brand_avg / (np.linalg.norm(brand_avg) + 1e-8)
                post_norm      = brand_embeds[pos]  # already L2-normalised

                cos_sim       = np.dot(post_norm, brand_avg_norm)
                cos_sim       = float(np.clip(cos_sim, -1.0, 1.0))
                deviations[row_i] = 1.0 - cos_sim   # distance = 1 - similarity

        logger.info(
            f"Brand voice deviation: mean={deviations.mean():.4f}  "
            f"std={deviations.std():.4f}  max={deviations.max():.4f}"
        )
        return deviations

    # ── fit_transform convenience ─────────────────────────────────────────────

    def fit_transform(self, df: pd.DataFrame, text_col: str = "text_content") -> pd.DataFrame:
        """
        End-to-end: fit on df texts, encode, add embedding cols + deviation score.

        Adds to df:
          - bert_emb_0 … bert_emb_767  (768 float columns, one per dim)
          - brand_voice_deviation       (float, cosine distance from brand avg)
        """
        texts = df[text_col].fillna("").tolist()

        # Fit + encode
        self.fit(texts)
        embeddings = self.encode(texts)

        # Attach as columns
        emb_cols = [f"bert_emb_{i}" for i in range(BERT_DIM)]
        emb_df   = pd.DataFrame(embeddings, columns=emb_cols, index=df.index)
        df       = pd.concat([df, emb_df], axis=1)

        # Brand voice deviation score
        df["brand_voice_deviation"] = self.compute_brand_voice_deviation(
            df, embeddings, brand_col="brand_name"
        )

        logger.info(
            f"fit_transform complete | df shape: {df.shape} | "
            f"new cols: {len(emb_cols)+1} ({BERT_DIM} BERT + 1 deviation)"
        )
        return df

    # ── Transform only (for val/test) ─────────────────────────────────────────

    def transform(self, df: pd.DataFrame, text_col: str = "text_content") -> pd.DataFrame:
        """
        Encode using already-fitted pipeline (no refitting).
        Use this for val and test splits.
        """
        if not self._is_fitted:
            raise RuntimeError("Call fit_transform() on train data first.")

        texts      = df[text_col].fillna("").tolist()
        embeddings = self.encode(texts)

        emb_cols = [f"bert_emb_{i}" for i in range(BERT_DIM)]
        emb_df   = pd.DataFrame(embeddings, columns=emb_cols, index=df.index)
        df       = pd.concat([df, emb_df], axis=1)

        df["brand_voice_deviation"] = self.compute_brand_voice_deviation(
            df, embeddings, brand_col="brand_name"
        )
        return df
