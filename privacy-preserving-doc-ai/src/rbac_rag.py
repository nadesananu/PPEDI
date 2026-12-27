"""
Permission-Aware (RBAC) Vector Store using LangChain + Local Embeddings + ChromaDB.
Enforces metadata PRE-FILTERING before similarity search (0% unauthorized retrieval).
Includes automatic lightweight local fallback so Streamlit Cloud / Colab never crashes
on ONNX or ChromaDB version mismatches.
"""

from __future__ import annotations

import hashlib
import math
import re
import tempfile
import uuid
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader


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
        self.embeddings = embeddings if embeddings is not None else LocalONNXMiniLMEmbeddings()
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=1400,
            chunk_overlap=250,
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
        k: int = 4,
        category_filter: Optional[str] = None,
    ) -> List[Document]:
        """
        Step 2 (RBAC Filter) + Step 3 (Data Minimization: top 3-5 chunks).
        Enforces metadata PRE-FILTERING before vector similarity search.
        """
        if user_role not in ROLE_PERMISSIONS:
            return []

        role_key = _role_meta_key(user_role)
        if category_filter and category_filter not in ROLE_PERMISSIONS[user_role]:
            return []

        # Hybrid RBAC-Pre-Filtered Retrieval (Vector Similarity + Exact Keyword/Phrase Boost)
        # Step 1: Strictly filter by user_role BEFORE any scoring (0% unauthorized retrieval)
        allowed_pool = [
            (doc, vec)
            for doc, vec in self._mem_docs
            if doc.metadata.get(role_key) is True
            and (category_filter is None or doc.metadata.get("category") == category_filter)
        ]
        if not allowed_pool:
            return []

        # Step 2: Vector candidates from ChromaDB (with strict RBAC where pre-filter)
        chroma_rank: Dict[str, float] = {}
        if self.vectorstore is not None:
            role_filter = {role_key: True}
            if category_filter:
                where_filter: Dict[str, object] = {"$and": [role_filter, {"category": category_filter}]}
            else:
                where_filter = role_filter
            try:
                c_docs = self.vectorstore.similarity_search(query=query, k=max(k * 2, 8), filter=where_filter)
                for rank_idx, cd in enumerate(c_docs):
                    cid = str(cd.metadata.get("chunk_id", ""))
                    chroma_rank[cid] = 1.0 / (rank_idx + 1.0)
            except Exception:
                pass

        # Step 3: Exact keyword, synonym & bigram phrase boost (finds exact legal blocks like "Owner Trustee" on page 76!)
        stop = {"what", "who", "is", "the", "in", "of", "for", "to", "a", "an", "and", "or", "on", "are", "from", "this", "that", "about", "document", "contract", "page"}
        synonyms = {
            "address": ["street", "avenue", "square", "attn", "telephone", "suite", "floor", "notice"],
            "phone": ["telephone", "tel", "fax"],
            "contact": ["attn", "telephone", "email", "street"],
            "fee": ["compensation", "payment", "rate", "price"],
        }
        q_low = query.lower().strip()
        q_terms = [t for t in re.findall(r"[a-z0-9]+", q_low) if len(t) >= 3 and t not in stop]
        q_bigrams = [f"{q_terms[i]} {q_terms[i+1]}" for i in range(len(q_terms) - 1)]
        q_trigrams = [f"{q_terms[i]} {q_terms[i+1]} {q_terms[i+2]}" for i in range(len(q_terms) - 2)]
        syn_terms = [s for t in q_terms for s in synonyms.get(t, [])]
        q_vec = self.embeddings.embed_query(query)

        wants_address = any(w in q_low for w in ("address", "street", "location", "contact", "telephone", "phone", "notice"))
        addr_block_re = re.compile(
            r"(\b\d{2,5}\s+[a-z0-9.\s]{2,30}\b(street|st\.|avenue|ave\.|square|boulevard|blvd|road|rd\.|drive|plaza|lane|parkway)\b|\b\d{5}(?:-\d{4})?\b|attn:|telephone:)"
        )

        scored: List[Tuple[float, Document]] = []
        for doc, vec in allowed_pool:
            cid = str(doc.metadata.get("chunk_id", ""))
            text_low = doc.page_content.lower()
            doc_id_low = str(doc.metadata.get("doc_id", "")).lower()

            vec_score = _cosine(q_vec, vec)
            chroma_bonus = chroma_rank.get(cid, 0.0) * 0.45

            term_hits = sum(1 for t in q_terms if (t in text_low or t in doc_id_low))
            term_score = (term_hits / len(q_terms)) if q_terms else 0.0
            syn_hits = sum(1 for s in syn_terms if s in text_low)
            syn_bonus = min(syn_hits * 0.25, 0.85)
            phrase_hits = sum(1 for bg in q_bigrams if bg in text_low)
            trigram_hits = sum(1 for tg in q_trigrams if tg in text_low)
            exact_full_bonus = 2.0 if (len(q_low) >= 6 and q_low in text_low) else 0.0
            phrase_bonus = min(phrase_hits * 0.65 + trigram_hits * 1.2, 2.2) + exact_full_bonus

            # Strong boost when query asks for an address/contact and chunk contains an actual street/ZIP/Attn block
            addr_bonus = 0.0
            if wants_address:
                addr_matches = len(addr_block_re.findall(text_low))
                if addr_matches >= 2:
                    addr_bonus = 1.6
                elif addr_matches == 1:
                    addr_bonus = 0.7

            total_score = vec_score + chroma_bonus + (term_score * 0.9) + syn_bonus + phrase_bonus + addr_bonus
            scored.append((total_score, doc))

        scored.sort(key=lambda item: item[0], reverse=True)
        return [doc for _, doc in scored[:k]]
