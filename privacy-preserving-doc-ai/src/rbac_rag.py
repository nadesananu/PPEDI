"""
Permission-Aware (RBAC) Vector Store using LangChain + Local Embeddings + ChromaDB.
Enforces metadata PRE-FILTERING before similarity search (0% unauthorized retrieval).
Includes automatic lightweight local fallback so Streamlit Cloud / Colab never crashes
on ONNX or ChromaDB version mismatches.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import tempfile
import urllib.request
import uuid
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader


class OpenAIRESTEmbeddings(Embeddings):
    """High-accuracy OpenAI text-embedding-3-large via REST (zero extra RAM on Streamlit Cloud)."""

    def __init__(self, api_key: str, model: str = "text-embedding-3-large") -> None:
        self.api_key = api_key
        self.model = model

    def _call(self, texts: List[str]) -> List[List[float]]:
        req = urllib.request.Request(
            "https://api.openai.com/v1/embeddings",
            data=json.dumps({"model": self.model, "input": texts}).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
                "User-Agent": "PPEDI-App",
            },
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=20) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        return [item["embedding"] for item in sorted(data["data"], key=lambda x: x["index"])]

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        return self._call(texts)

    def embed_query(self, text: str) -> List[float]:
        return self._call([text])[0]


def build_best_embeddings(embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2") -> Embeddings:
    """
    Select the strongest available embedding model for the current environment:
    1. OpenAI `text-embedding-3-large` if OPENAI_API_KEY is configured (zero local RAM)
    2. Local `BAAI/bge-m3` or `intfloat/e5-large-v2` if EMBEDDING_MODEL is set & sentence-transformers is installed
    3. Lightweight local ONNX `all-MiniLM-L6-v2` (default on Streamlit Cloud Free Tier)
    """
    openai_key = os.getenv("OPENAI_API_KEY", "").strip()
    env_model = os.getenv("EMBEDDING_MODEL", "").strip()
    if openai_key and (not env_model or "text-embedding" in env_model):
        try:
            emb = OpenAIRESTEmbeddings(api_key=openai_key, model=env_model or "text-embedding-3-large")
            _ = emb.embed_query("warmup")
            return emb
        except Exception:
            pass

    if env_model and env_model != "sentence-transformers/all-MiniLM-L6-v2":
        try:
            from langchain_huggingface import HuggingFaceEmbeddings

            return HuggingFaceEmbeddings(model_name=env_model)
        except Exception:
            pass

    return LocalONNXMiniLMEmbeddings()


def expand_query_locally(query: str) -> List[str]:
    """
    100% local, privacy-preserving query rewriter (zero PII sent externally).
    Expands e.g. "Daniel Koh's email address" -> ["Daniel Koh's email address",
    "Daniel Koh email", "daniel.koh@", "Daniel Koh business email contact"].
    """
    variants: List[str] = [query.strip()]
    q_clean = re.sub(r"(?:'s|’s)\b", "", query).strip()
    if q_clean.lower() != query.strip().lower():
        variants.append(q_clean)

    # Detect multi-word proper names like "Daniel Koh" and synthesize dot-email handle ("daniel.koh@")
    name_matches = re.findall(r"\b([A-Z][a-z]{1,20})\s+([A-Z][a-z]{1,20})\b", q_clean)
    low = q_clean.lower()
    wants_email = any(w in low for w in ("email", "e-mail", "mail", "contact"))
    wants_phone = any(w in low for w in ("phone", "telephone", "mobile", "number", "contact"))

    for first, last in name_matches:
        if wants_email:
            variants.append(f"{first.lower()}.{last.lower()}@")
            variants.append(f"{first} {last} business email directory")
        if wants_phone:
            variants.append(f"{first} {last} direct phone telephone")

    if "call detail" in low:
        variants.append("Call Detail Records CDR calling number called number duration source IP")
    if "voice call" in low:
        variants.append("Voice Call Record transcript recording Call ID VCR")
    if "email header" in low:
        variants.append("Email Headers Received From To Cc Message-ID X-Originating-IP")

    # Deduplicate preserving order
    return list(dict.fromkeys(v for v in variants if v))


class HybridReranker:
    """
    Stage-2 Reranker (Top-25 candidates -> Top-K final chunks):
    1. Cohere Rerank API (`rerank-v3.5`) if COHERE_API_KEY is configured
    2. Local `BAAI/bge-reranker-v2-m3` if USE_LOCAL_BGE_RERANKER=true (for GPU/Colab/16GB+ VPS)
    3. Built-in Zero-RAM Cross-Term Proximity & Coverage Reranker (Streamlit Cloud Free Tier)
    """

    def __init__(self) -> None:
        self.cohere_key = os.getenv("COHERE_API_KEY", "").strip()
        self._bge_model = None
        if os.getenv("USE_LOCAL_BGE_RERANKER", "").lower() in {"1", "true", "yes"}:
            try:
                from sentence_transformers import CrossEncoder

                self._bge_model = CrossEncoder("BAAI/bge-reranker-v2-m3")
            except Exception:
                self._bge_model = None

    def rerank(
        self,
        query: str,
        expanded_queries: List[str],
        candidates: List[Tuple[float, Document]],
        top_k: int,
    ) -> List[Document]:
        if not candidates:
            return []

        docs = [d for _, d in candidates]

        # Tier 1: Cohere Rerank API (if COHERE_API_KEY set)
        if self.cohere_key:
            try:
                payload = {
                    "model": "rerank-v3.5",
                    "query": query,
                    "documents": [d.page_content for d in docs],
                    "top_n": min(top_k, len(docs)),
                }
                req = urllib.request.Request(
                    "https://api.cohere.com/v2/rerank",
                    data=json.dumps(payload).encode("utf-8"),
                    headers={
                        "Authorization": f"Bearer {self.cohere_key}",
                        "Content-Type": "application/json",
                        "User-Agent": "PPEDI-App",
                    },
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=10) as resp:
                    res = json.loads(resp.read().decode("utf-8"))
                return [docs[item["index"]] for item in res.get("results", [])[:top_k]]
            except Exception:
                pass

        # Tier 2: Local bge-reranker-v2-m3 cross-encoder (if enabled on GPU/Colab/VPS)
        if self._bge_model is not None:
            try:
                pairs = [[query, d.page_content] for d in docs]
                scores = self._bge_model.predict(pairs)
                ranked = sorted(zip(scores, docs), key=lambda x: float(x[0]), reverse=True)
                return [d for _, d in ranked[:top_k]]
            except Exception:
                pass

        # Tier 3: Zero-RAM Cross-Term Proximity & Exact-Coverage Reranker
        stop = {"what", "whats", "who", "is", "the", "in", "of", "for", "to", "a", "an", "and", "or", "on", "are", "from"}
        base_terms = [t for t in re.findall(r"[a-z0-9@._]+", query.lower()) if len(t) >= 2 and t not in stop]
        extra_handles = [q.lower() for q in expanded_queries[1:] if "@" in q]

        reranked: List[Tuple[float, Document]] = []
        for rrf_score, doc in candidates:
            text_low = doc.page_content.lower()
            lines = text_low.splitlines()

            # 1. Coverage of query terms
            coverage = (sum(1 for t in base_terms if t in text_low) / len(base_terms)) if base_terms else 0.0

            # 2. Same-line / close-proximity co-occurrence bonus (huge win for directories & tables!)
            line_cooccur = 0.0
            for ln in lines:
                hits_in_line = sum(1 for t in base_terms if t in ln)
                if hits_in_line >= 2:
                    line_cooccur = max(line_cooccur, hits_in_line / max(len(base_terms), 1))

            # 3. Synthesized handle hit (e.g., "daniel.koh@" appears directly in the chunk!)
            handle_bonus = 1.5 if any(h in text_low for h in extra_handles) else 0.0

            final_score = (rrf_score * 30.0) + (coverage * 1.2) + (line_cooccur * 1.5) + handle_bonus
            reranked.append((final_score, doc))

        reranked.sort(key=lambda x: x[0], reverse=True)
        return [d for _, d in reranked[:top_k]]


class _PurePythonLocalEmbeddings(Embeddings):
    """Zero-dependency 384-dim local word + char-ngram hashed cosine embeddings."""

    def __init__(self, dim: int = 384) -> None:
        self.dim = dim

    def _embed_one(self, text: str) -> List[float]:
        vec = [0.0] * self.dim
        tokens = re.findall(r"[a-z0-9]+", text.lower())
        if not tokens:
            return vec
        features: List[str] = list(tokens)
        # Add bigrams + 4-char subwords for strong semantic/keyword overlap
        for i in range(len(tokens) - 1):
            features.append(f"{tokens[i]}_{tokens[i + 1]}")
        for tok in tokens:
            if len(tok) >= 4:
                for j in range(len(tok) - 3):
                    features.append(f"#{tok[j:j+4]}")
        for feat in features:
            digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
            h = int.from_bytes(digest, "little")
            idx = h % self.dim
            sign = 1.0 if ((h >> 16) & 1) else -1.0
            vec[idx] += sign
        norm = math.sqrt(sum(v * v for v in vec))
        if norm > 0:
            vec = [v / norm for v in vec]
        return vec

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        return [self._embed_one(t) for t in texts]

    def embed_query(self, text: str) -> List[float]:
        return self._embed_one(text)


class LocalONNXMiniLMEmbeddings(Embeddings):
    """100% local all-MiniLM-L6-v2 embeddings via ONNX Runtime with safe pure-Python fallback."""

    def __init__(self) -> None:
        self._fallback = _PurePythonLocalEmbeddings(dim=384)
        self._ef = None
        try:
            from chromadb.utils.embedding_functions import DefaultEmbeddingFunction

            ef = DefaultEmbeddingFunction()
            # Warmup & verify output converts cleanly to List[float]
            probe = ef(["healthcheck"])
            _ = [float(x) for x in probe[0]]
            self._ef = ef
        except Exception:
            self._ef = None

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        if self._ef is not None:
            try:
                return [[float(x) for x in vec] for vec in self._ef(texts)]
            except Exception:
                self._ef = None
        return self._fallback.embed_documents(texts)

    def embed_query(self, text: str) -> List[float]:
        if self._ef is not None:
            try:
                return [float(x) for x in self._ef([text])[0]]
            except Exception:
                self._ef = None
        return self._fallback.embed_query(text)


# Role-to-Document-Category Access Matrix (Step 2 RBAC Policy)
ROLE_PERMISSIONS: Dict[str, List[str]] = {
    "Admin": ["contracts", "invoices", "hr_records", "compliance", "medical", "financial"],
    "HR_Manager": ["hr_records", "contracts"],
    "Sales_Ops": ["contracts", "invoices"],
    "Finance_Manager": ["invoices", "financial", "contracts"],
    "Compliance_Officer": ["compliance", "contracts"],
    "Clinician": ["medical"],
    "Regular_Staff": ["contracts"],  # Explicitly BLOCKED from hr_records, financial, medical, compliance, invoices
}

ALL_ROLES = list(ROLE_PERMISSIONS.keys())


def _roles_allowed_for_category(category: str) -> List[str]:
    return [role for role, cats in ROLE_PERMISSIONS.items() if category in cats]


def _role_meta_key(role: str) -> str:
    return f"allow_{role.lower()}"


def _cosine(a: List[float], b: List[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


class RBACVectorStore:
    """ChromaDB vector store with local embeddings, strict RBAC pre-filtering, and safe fallback."""

    def __init__(
        self,
        persist_directory: Optional[str | Path] = "./chroma_db",
        embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2",
        reset: bool = False,
        in_memory: bool = False,
        collection_name: str = "enterprise_docs_rbac",
        embeddings: Optional[Embeddings] = None,
    ) -> None:
        self.collection_name = collection_name
        self.embeddings = embeddings if embeddings is not None else build_best_embeddings(embedding_model)
        self.reranker = HybridReranker()
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=1100,
            chunk_overlap=200,
            separators=["\n\n", "\n", ". ", " "],
        )
        self._mem_docs: List[Tuple[Document, List[float]]] = []
        self.vectorstore = None

        try:
            import chromadb
            from langchain_chroma import Chroma

            if in_memory:
                client = chromadb.EphemeralClient()
                self.persist_directory = None
            else:
                if reset or persist_directory is None:
                    base_tmp = Path(tempfile.gettempdir()) / f"ppedi_chroma_{uuid.uuid4().hex[:10]}"
                    base_tmp.mkdir(parents=True, exist_ok=True)
                    self.persist_directory = base_tmp
                else:
                    self.persist_directory = Path(persist_directory).resolve()
                    self.persist_directory.mkdir(parents=True, exist_ok=True)
                client = chromadb.PersistentClient(path=str(self.persist_directory))

            self.vectorstore = Chroma(
                client=client,
                collection_name=self.collection_name,
                embedding_function=self.embeddings,
            )
        except Exception:
            self.persist_directory = None
            self.vectorstore = None

    def _read_file_text(self, file_path: Path) -> str:
        if file_path.suffix.lower() == ".pdf":
            reader = PdfReader(str(file_path))
            pages = [f"[Page {i+1}]\n{page.extract_text() or ''}" for i, page in enumerate(reader.pages)]
            return "\n\n".join(pages)
        return file_path.read_text(encoding="utf-8")

    def ingest_file(
        self,
        file_path: str | Path,
        category: str,
        allowed_roles: Optional[List[str]] = None,
    ) -> int:
        """Load, chunk, stamp with RBAC boolean flags, and index a single file locally."""
        path = Path(file_path)
        raw_text = self._read_file_text(path)
        roles = allowed_roles if allowed_roles is not None else _roles_allowed_for_category(category)

        chunks = self.splitter.split_text(raw_text)
        docs: List[Document] = []
        for idx, chunk in enumerate(chunks, start=1):
            metadata: Dict[str, object] = {
                "doc_id": path.name,
                "category": category,
                "chunk_id": f"{path.stem}#chunk-{idx}",
                "source_path": str(path),
            }
            for role in ALL_ROLES:
                metadata[_role_meta_key(role)] = role in roles
            docs.append(Document(page_content=chunk, metadata=metadata))

        if docs:
            # Always keep an in-process copy for fast RBAC-filtered hybrid keyword+phrase scoring
            vecs = self.embeddings.embed_documents([d.page_content for d in docs])
            for doc, vec in zip(docs, vecs):
                self._mem_docs.append((doc, vec))

            if self.vectorstore is not None:
                try:
                    self.vectorstore.add_documents(docs)
                except Exception:
                    self.vectorstore = None
        return len(docs)

    def ingest_directory(self, data_dir: str | Path) -> Dict[str, int]:
        """Ingest all category subfolders inside data/ with automatic RBAC tagging."""
        root = Path(data_dir)
        counts: Dict[str, int] = {}
        for category_dir in sorted(p for p in root.iterdir() if p.is_dir()):
            category = category_dir.name
            total_chunks = 0
            for file_path in sorted(category_dir.iterdir()):
                if file_path.suffix.lower() in {".txt", ".pdf", ".md"}:
                    total_chunks += self.ingest_file(file_path, category=category)
            counts[category] = total_chunks
        return counts

    def retrieve(
        self,
        query: str,
        user_role: str,
        k: int = 8,
        category_filter: Optional[str] = None,
    ) -> List[Document]:
        """
        Step 2 (RBAC Pre-Filter) + Step 3 (Hybrid Search: Okapi BM25 + Vector Embeddings via RRF).
        Strictly enforces RBAC metadata filtering BEFORE any BM25 or vector scoring (0% leakage).
        """
        if user_role not in ROLE_PERMISSIONS:
            return []

        role_key = _role_meta_key(user_role)
        if category_filter and category_filter not in ROLE_PERMISSIONS[user_role]:
            return []

        # Step 1: Strictly pre-filter by user_role BEFORE scoring (0% unauthorized retrieval)
        allowed_pool = [
            (doc, vec)
            for doc, vec in self._mem_docs
            if doc.metadata.get(role_key) is True
            and (category_filter is None or doc.metadata.get("category") == category_filter)
        ]
        if not allowed_pool:
            return []

        # Step 1b: Privacy-Preserving Local Query Rewriting (expands e.g. "Daniel Koh's email" -> "daniel.koh@")
        expanded_queries = expand_query_locally(query)
        expanded_query_text = " ".join(expanded_queries)

        # Step 2: Dense Vector Ranking (ChromaDB pre-filtered + local cosine similarity)
        chroma_rank: Dict[str, int] = {}
        if self.vectorstore is not None:
            role_filter = {role_key: True}
            where_filter: Dict[str, object] = (
                {"$and": [role_filter, {"category": category_filter}]} if category_filter else role_filter
            )
            try:
                c_docs = self.vectorstore.similarity_search(query=expanded_query_text, k=max(k * 3, 25), filter=where_filter)
                for r_idx, cd in enumerate(c_docs, start=1):
                    chroma_rank[str(cd.metadata.get("chunk_id", ""))] = r_idx
            except Exception:
                pass

        q_vec = self.embeddings.embed_query(expanded_query_text)
        vec_scored = sorted(
            [(idx, _cosine(q_vec, vec)) for idx, (_, vec) in enumerate(allowed_pool)],
            key=lambda x: x[1],
            reverse=True,
        )
        vec_rank_map = {idx: rank for rank, (idx, _) in enumerate(vec_scored, start=1)}

        # Step 3: True Okapi BM25 Sparse Ranking (k1=1.5, b=0.75) + Exact Phrase Boost
        stop = {
            "what", "whats", "who", "is", "the", "in", "of", "for", "to", "a", "an", "and", "or",
            "on", "are", "from", "this", "that", "about", "document", "contract", "page",
        }
        synonyms = {
            "address": ["street", "avenue", "square", "attn", "telephone", "suite", "floor", "notice"],
            "email": ["mail", "directory", "contact", "dpo"],
            "phone": ["telephone", "tel", "fax", "mobile"],
            "contact": ["attn", "telephone", "email", "street"],
            "fee": ["compensation", "payment", "rate", "price"],
        }
        q_low = query.lower().strip()
        q_tokens = [t for t in re.findall(r"[a-z0-9]+", q_low) if len(t) >= 2 and t not in stop]
        if not q_tokens:
            q_tokens = re.findall(r"[a-z0-9]+", q_low)
        q_bigrams = [f"{q_tokens[i]} {q_tokens[i+1]}" for i in range(len(q_tokens) - 1)]
        q_trigrams = [f"{q_tokens[i]} {q_tokens[i+1]} {q_tokens[i+2]}" for i in range(len(q_tokens) - 2)]
        rewrite_tokens = [t for eq in expanded_queries[1:] for t in re.findall(r"[a-z0-9]+", eq.lower()) if len(t) >= 2 and t not in stop]
        expanded_terms = list(dict.fromkeys(q_tokens + rewrite_tokens + [s for t in q_tokens for s in synonyms.get(t, [])]))

        # Tokenize all RBAC-allowed chunks for BM25 DF & avgdl
        doc_token_lists: List[List[str]] = []
        doc_term_freqs: List[Dict[str, int]] = []
        df_counts: Dict[str, int] = {}

        for doc, _ in allowed_pool:
            combined = f"{doc.metadata.get('doc_id', '')} {doc.page_content}".lower()
            toks = re.findall(r"[a-z0-9]+", combined)
            doc_token_lists.append(toks)
            tf: Dict[str, int] = {}
            for tok in toks:
                tf[tok] = tf.get(tok, 0) + 1
            doc_term_freqs.append(tf)
            for unique_tok in tf:
                df_counts[unique_tok] = df_counts.get(unique_tok, 0) + 1

        N = len(allowed_pool)
        avgdl = sum(len(tl) for tl in doc_token_lists) / max(N, 1)
        k1, b = 1.5, 0.75

        wants_address = any(w in q_low for w in ("address", "street", "location", "contact", "telephone", "phone", "notice"))
        addr_block_re = re.compile(
            r"(\b\d{2,5}\s+[a-z0-9.\s]{2,30}\b(street|st\.|avenue|ave\.|square|boulevard|blvd|road|rd\.|drive|plaza|lane|parkway)\b|\b\d{5}(?:-\d{4})?\b|attn:|telephone:)"
        )

        bm25_scores: List[Tuple[int, float]] = []
        for idx, (doc, _) in enumerate(allowed_pool):
            dl = len(doc_token_lists[idx])
            tf_map = doc_term_freqs[idx]
            text_low = doc.page_content.lower()

            score = 0.0
            for term in expanded_terms:
                tf = tf_map.get(term, 0)
                if tf == 0:
                    continue
                df = df_counts.get(term, 0)
                idf = math.log(((N - df + 0.5) / (df + 0.5)) + 1.0)
                weight = 1.0 if term in q_tokens else 0.45
                score += weight * idf * ((tf * (k1 + 1.0)) / (tf + k1 * (1.0 - b + b * (dl / max(avgdl, 1.0)))))

            # Exact multi-word phrase boosts (e.g., "call detail", "voice call records", "owner trustee")
            for bg in q_bigrams:
                if bg in text_low:
                    score += 3.0
            for tg in q_trigrams:
                if tg in text_low:
                    score += 5.0
            if len(q_low) >= 6 and q_low in text_low:
                score += 6.0

            if wants_address:
                addr_matches = len(addr_block_re.findall(text_low))
                if addr_matches >= 2:
                    score += 4.0
                elif addr_matches == 1:
                    score += 1.5

            bm25_scores.append((idx, score))

        bm25_scores.sort(key=lambda x: x[1], reverse=True)
        bm25_rank_map = {idx: rank for rank, (idx, _) in enumerate(bm25_scores, start=1)}
        bm25_val_map = dict(bm25_scores)

        # Step 4: Reciprocal Rank Fusion (RRF: BM25 + Vector Embeddings)
        rrf_k = 60.0
        fused: List[Tuple[float, Document]] = []
        for idx, (doc, _) in enumerate(allowed_pool):
            cid = str(doc.metadata.get("chunk_id", ""))
            v_rank = vec_rank_map[idx]
            b_rank = bm25_rank_map[idx]
            c_rank = chroma_rank.get(cid)

            # Weight BM25 slightly higher when exact lexical matches exist
            bm25_weight = 1.4 if bm25_val_map[idx] > 0 else 0.2
            rrf_score = (1.0 / (rrf_k + v_rank)) + (bm25_weight / (rrf_k + b_rank))
            if c_rank is not None:
                rrf_score += 0.5 / (rrf_k + c_rank)
            fused.append((rrf_score, doc))

        fused.sort(key=lambda item: item[0], reverse=True)
        # Step 5: Two-Stage Reranker — take Top 25 RRF candidates, rerank down to final Top-K
        top_candidates = fused[: max(25, k * 3)]
        return self.reranker.rerank(
            query=query,
            expanded_queries=expanded_queries,
            candidates=top_candidates,
            top_k=k,
        )
