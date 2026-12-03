import re
import faiss
import numpy as np
from pypdf import PdfReader
from rank_bm25 import BM25Okapi
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer, CrossEncoder
import config


class RAGEngine:
    """Core Hybrid RAG engine: Dense (FAISS) + Sparse (BM25) + RRF Fusion + Cross-Encoder Reranking."""

    def __init__(self):
        self.bi_encoder = SentenceTransformer(config.EMBEDDING_MODEL_NAME)
        self.cross_encoder = CrossEncoder(config.RERANKER_MODEL_NAME)
        self.index = None
        self.bm25 = None
        self.chunks_meta = []

    @staticmethod
    def _tokenize(text: str) -> list[str]:
        """Simple lowercase alphanumeric tokenizer for BM25."""
        return re.findall(r"\w+", text.lower())

    def index_pdf(self, pdf_source) -> int:
        """Extract text page-by-page, chunk with metadata, and build both FAISS and BM25 indices."""
        reader = PdfReader(pdf_source)
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=config.CHUNK_SIZE,
            chunk_overlap=config.CHUNK_OVERLAP,
            separators=["\n\n", "\n", ".", " ", ""]
        )

        self.chunks_meta = []
        for page_idx, page in enumerate(reader.pages):
            page_text = page.extract_text()
            if not page_text:
                continue
            for chunk in text_splitter.split_text(page_text):
                self.chunks_meta.append({
                    "text": chunk,
                    "page": page_idx + 1
                })

        texts = [item["text"] for item in self.chunks_meta]

        # 1. Build Dense Index (FAISS)
        embeddings = self.bi_encoder.encode(texts, normalize_embeddings=True)
        embeddings = np.array(embeddings).astype("float32")
        self.index = faiss.IndexFlatIP(embeddings.shape[1])
        self.index.add(embeddings)

        # 2. Build Sparse Index (BM25)
        tokenized_corpus = [self._tokenize(t) for t in texts]
        self.bm25 = BM25Okapi(tokenized_corpus)

        return len(self.chunks_meta)

    def retrieve(self, query: str, initial_k: int = None, final_k: int = None) -> list:
        """Hybrid retrieval (FAISS + BM25 via RRF) followed by Cross-Encoder reranking."""
        if self.index is None or self.bm25 is None or not self.chunks_meta:
            return []

        init_k = min(initial_k or config.INITIAL_TOP_K, len(self.chunks_meta))
        fin_k = final_k or config.FINAL_TOP_K

        # Stage 1A: Dense search (FAISS) with BGE query instruction
        encoded_query = (
            f"{config.QUERY_INSTRUCTION}{query}"
            if "bge" in config.EMBEDDING_MODEL_NAME.lower()
            else query
        )
        query_vec = self.bi_encoder.encode([encoded_query], normalize_embeddings=True).astype("float32")
        _, dense_indices = self.index.search(query_vec, init_k)
        dense_rank_list = [int(idx) for idx in dense_indices[0] if idx != -1]

        # Stage 1B: Sparse search (BM25)
        tokenized_query = self._tokenize(query)
        bm25_scores = self.bm25.get_scores(tokenized_query)
        sparse_rank_list = np.argsort(bm25_scores)[::-1][:init_k].tolist()

        # Stage 1C: Reciprocal Rank Fusion (RRF)
        rrf_scores = {}
        for rank, doc_idx in enumerate(dense_rank_list, start=1):
            rrf_scores[doc_idx] = rrf_scores.get(doc_idx, 0.0) + 1.0 / (config.RRF_K + rank)
        for rank, doc_idx in enumerate(sparse_rank_list, start=1):
            rrf_scores[doc_idx] = rrf_scores.get(doc_idx, 0.0) + 1.0 / (config.RRF_K + rank)

        # Take top init_k fused candidates
        fused_indices = sorted(rrf_scores.keys(), key=lambda idx: rrf_scores[idx], reverse=True)[:init_k]
        candidates = [self.chunks_meta[idx] for idx in fused_indices]

        if not candidates:
            return []

        # Stage 2: Cross-Encoder Reranking
        pairs = [[query, item["text"]] for item in candidates]
        rerank_scores = self.cross_encoder.predict(pairs)

        scored = sorted(zip(rerank_scores, candidates), key=lambda x: x[0], reverse=True)
        return scored[:fin_k]