"""
Permission-Aware (RBAC) Vector Store using LangChain + Local HuggingFace Embeddings + ChromaDB.
Enforces metadata PRE-FILTERING before similarity search (0% unauthorized retrieval).
"""

from __future__ import annotations

import tempfile
import uuid
from pathlib import Path
from typing import Dict, List, Optional

import chromadb
from chromadb.utils.embedding_functions import DefaultEmbeddingFunction
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader


class LocalONNXMiniLMEmbeddings(Embeddings):
    """100% local all-MiniLM-L6-v2 embeddings via ONNX Runtime (fast & low-RAM for Cloud/Colab)."""

    def __init__(self) -> None:
        self._ef = DefaultEmbeddingFunction()

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        return [list(map(float, vec)) for vec in self._ef(texts)]

    def embed_query(self, text: str) -> List[float]:
        return list(map(float, self._ef([text])[0]))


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


class RBACVectorStore:
    """ChromaDB vector store with local embeddings and strict RBAC pre-filtering."""

    def __init__(
        self,
        persist_directory: Optional[str | Path] = "./chroma_db",
        embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2",
        reset: bool = False,
        in_memory: bool = False,
    ) -> None:
        self.collection_name = "enterprise_docs_rbac"

        if in_memory:
            client = chromadb.EphemeralClient()
            self.persist_directory = None
        else:
            # When reset=True, allocate a brand-new writable temp directory instead of deleting
            # an open SQLite folder (prevents ChromaDB Rust code 1032 readonly errors in Colab).
            if reset or persist_directory is None:
                base_tmp = Path(tempfile.gettempdir()) / f"ppedi_chroma_{uuid.uuid4().hex[:10]}"
                base_tmp.mkdir(parents=True, exist_ok=True)
                self.persist_directory = base_tmp
            else:
                self.persist_directory = Path(persist_directory).resolve()
                self.persist_directory.mkdir(parents=True, exist_ok=True)

            client = chromadb.PersistentClient(path=str(self.persist_directory))

        # 100% local embeddings (ONNX all-MiniLM-L6-v2) — zero text sent to external embedding APIs
        self.embeddings = LocalONNXMiniLMEmbeddings()
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=750,
            chunk_overlap=100,
            separators=["\n\n", "\n", ". ", " "],
        )
        self.vectorstore = Chroma(
            client=client,
            collection_name=self.collection_name,
            embedding_function=self.embeddings,
        )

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
            self.vectorstore.add_documents(docs)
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
        ChromaDB enforces the metadata filter BEFORE vector similarity search.
        """
        if user_role not in ROLE_PERMISSIONS:
            return []

        role_filter = {_role_meta_key(user_role): True}
        if category_filter:
            # Explicit permission check: if the role cannot access that category, return [] immediately
            if category_filter not in ROLE_PERMISSIONS[user_role]:
                return []
            where_filter: Dict[str, object] = {
                "$and": [role_filter, {"category": category_filter}]
            }
        else:
            where_filter = role_filter

        return self.vectorstore.similarity_search(query=query, k=k, filter=where_filter)
