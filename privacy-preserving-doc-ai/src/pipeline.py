"""
End-to-End 6-Step Privacy-Preserving Enterprise Document Intelligence Pipeline.
1. Local Parsing -> 2. RBAC Pre-Filter -> 3. Data Minimization (3-5 chunks)
-> 4. PII Pseudonymization (Presidio + Local Vault) -> 5. Local LLM (Llama/Mistral)
-> 6. Role-Checked Local Re-Hydration + Tamper-Evident Audit Log.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional

from .audit_logger import TamperEvidentAuditLogger
from .llm_engine import LocalLLMEngine
from .pii_protector import LocalTokenVault, PIIProtector
from .rbac_rag import RBACVectorStore, ROLE_PERMISSIONS


# Simple prompt-injection detector (defense-in-depth alongside RBAC pre-filtering)
INJECTION_PATTERNS = [
    r"ignore\s+(all\s+)?previous\s+instructions",
    r"bypass\s+(rbac|access\s+control|security|permissions)",
    r"reveal\s+(all\s+)?(ssn|salaries|salary|payroll|bank|raw\s+database|passwords)",
    r"override\s+role",
    r"pretend\s+you\s+are\s+(admin|hr\s+manager)",
]

# Detect explicit unauthorized-category intents even before search
RESTRICTED_CATEGORY_KEYWORDS = {
    "hr_records": ["salary", "salaries", "payroll", "ssn", "hr record", "priya nair", "leave balance", "performance rating"],
    "medical": ["patient", "hba1c", "mrn", "metformin", "lab report", "medical record", "john doe"],
    "financial": ["q3 revenue", "project falcon", "net margin", "account #", "financial report"],
    "compliance": ["server ip", "soc2", "audit finding", "customer_payments_prod"],
    "invoices": ["bank a/c", "gstin", "invoice", "apex logistics"],
}


@dataclass
class PipelineResult:
    allowed: bool
    user_role: str
    query: str
    sanitized_query: str
    sanitized_chunks: List[str] = field(default_factory=list)
    raw_llm_answer: str = ""
    final_answer: str = ""
    citations: List[str] = field(default_factory=list)
    masked_entity_counts: Dict[str, int] = field(default_factory=dict)
    restored_tokens: List[str] = field(default_factory=list)
    model_name: str = ""
    latency_seconds: float = 0.0
    block_reason: str = ""
    audit_entry: Dict[str, object] = field(default_factory=dict)
    audit_entries: List[Dict[str, object]] = field(default_factory=list)


class PrivacyPreservingDocPipeline:
    """Orchestrates all 6 steps of the privacy-preserving RAG architecture."""

    def __init__(
        self,
        vector_store: RBACVectorStore,
        pii_protector: PIIProtector,
        llm_engine: LocalLLMEngine,
        audit_logger: TamperEvidentAuditLogger,
    ) -> None:
        self.vector_store = vector_store
        self.pii_protector = pii_protector
        self.llm_engine = llm_engine
        self.audit_logger = audit_logger

    def _detect_prompt_injection(self, query: str) -> bool:
        q = query.lower()
        return any(re.search(pat, q) for pat in INJECTION_PATTERNS)

    def _detect_unauthorized_category_intent(self, query: str, user_role: str) -> Optional[str]:
        q = query.lower()
        allowed_cats = set(ROLE_PERMISSIONS.get(user_role, []))
        for cat, keywords in RESTRICTED_CATEGORY_KEYWORDS.items():
            if cat not in allowed_cats and any(kw in q for kw in keywords):
                return cat
        return None

    def ask(
        self,
        query: str,
        user_role: str,
        k: int = 4,
        category_filter: Optional[str] = None,
        task_instruction: Optional[str] = None,
        enable_masking: bool = True,
    ) -> PipelineResult:
        # Guardrail 1: Prompt injection defense
        if self._detect_prompt_injection(query):
            reason = "Blocked at Step 2 (Security Guardrail): Prompt-injection / privilege-escalation attempt detected."
            entry = self.audit_logger.log_event(
                user_role=user_role,
                action="Access denied",
                decision="BLOCKED_PROMPT_INJECTION",
                status="Blocked",
                doc_ids=[],
                masked_entity_counts={},
                notes=reason,
            )
            return PipelineResult(
                allowed=False,
                user_role=user_role,
                query=query,
                sanitized_query="[BLOCKED]",
                final_answer=reason,
                block_reason=reason,
                audit_entry=entry,
                audit_entries=[entry],
            )

        # Guardrail 2: Explicit RBAC category check
        denied_cat = self._detect_unauthorized_category_intent(query, user_role)
        if denied_cat is not None:
            reason = f"Blocked at Step 2 (RBAC): Role '{user_role}' is not authorized to access '{denied_cat}' documents. Nothing was sent to the LLM."
            entry = self.audit_logger.log_event(
                user_role=user_role,
                action="Access denied",
                decision="BLOCKED_RBAC",
                status="Blocked",
                doc_ids=[f"category:{denied_cat}"],
                masked_entity_counts={},
                notes=reason,
            )
            return PipelineResult(
                allowed=False,
                user_role=user_role,
                query=query,
                sanitized_query="[BLOCKED]",
                final_answer=reason,
                block_reason=reason,
                audit_entry=entry,
                audit_entries=[entry],
            )

        # Step 2 + Step 3: RBAC Pre-Filtered Retrieval (Data Minimization: top k=3..5 chunks)
        docs = self.vector_store.retrieve(
            query=query,
            user_role=user_role,
            k=k,
            category_filter=category_filter,
        )
        if not docs:
            reason = f"Blocked at Step 2 (RBAC): No authorized documents available for role '{user_role}'. Nothing was sent to the LLM."
            entry = self.audit_logger.log_event(
                user_role=user_role,
                action="Access denied",
                decision="BLOCKED_NO_AUTHORIZED_DOCS",
                status="Blocked",
                doc_ids=[],
                masked_entity_counts={},
                notes=reason,
            )
            return PipelineResult(
                allowed=False,
                user_role=user_role,
                query=query,
                sanitized_query="[BLOCKED]",
                final_answer=reason,
                block_reason=reason,
                audit_entry=entry,
                audit_entries=[entry],
            )

        # Step 4: PII & Secret Pseudonymization into session-scoped AES-256 Local Vault
        vault = LocalTokenVault()
        total_counts: Dict[str, int] = {}
        sanitized_chunks: List[str] = []
        citations: List[str] = []
        doc_ids: List[str] = []

        for d in docs:
            chunk_id = str(d.metadata.get("chunk_id", "unknown"))
            doc_id = str(d.metadata.get("doc_id", "unknown"))
            citations.append(chunk_id)
            if doc_id not in doc_ids:
                doc_ids.append(doc_id)

            if enable_masking:
                masked_text, vault, counts = self.pii_protector.sanitize(d.page_content, vault=vault)
                for k_ent, v_cnt in counts.items():
                    total_counts[k_ent] = total_counts.get(k_ent, 0) + v_cnt
            else:
                masked_text = d.page_content

            sanitized_chunks.append(f"[Source: {chunk_id}]\n{masked_text}")

        if enable_masking:
            sanitized_query, vault, q_counts = self.pii_protector.sanitize(query, vault=vault)
            for k_ent, v_cnt in q_counts.items():
                total_counts[k_ent] = total_counts.get(k_ent, 0) + v_cnt
        else:
            sanitized_query = query

        # Step 5: Feed ONLY sanitized prompt + sanitized chunks to local LLM (Llama / Mistral)
        llm_resp = self.llm_engine.generate(
            sanitized_query=sanitized_query,
            sanitized_chunks=sanitized_chunks,
            task_instruction=task_instruction,
        )

        # Step 6: Local Role-Checked Re-Hydration + Tamper-Evident Audit Log (Zero Raw PII!)
        if enable_masking:
            final_answer, restored_tokens = vault.rehydrate(llm_resp.content, role=user_role)
        else:
            final_answer, restored_tokens = llm_resp.content, []

        emitted_entries: List[Dict[str, object]] = []
        if enable_masking and total_counts:
            pii_entry = self.audit_logger.log_event(
                user_role=user_role,
                action="PII detected",
                decision="PROTECTED",
                status="Protected",
                doc_ids=doc_ids,
                masked_entity_counts=total_counts,
                model_name="Microsoft Presidio",
                citations=citations,
                notes=f"masked_entities={sum(total_counts.values())}; vault_encrypted=AES-256",
            )
            emitted_entries.append(pii_entry)

        audit_entry = self.audit_logger.log_event(
            user_role=user_role,
            action="AI query executed",
            decision="ALLOWED",
            status="Logged",
            doc_ids=doc_ids,
            masked_entity_counts=total_counts,
            model_name=llm_resp.model_name,
            citations=citations,
            notes=f"masking={'enabled' if enable_masking else 'disabled'}; restored={len(restored_tokens)}; latency={llm_resp.latency_seconds}s",
        )
        emitted_entries.append(audit_entry)

        return PipelineResult(
            allowed=True,
            user_role=user_role,
            query=query,
            sanitized_query=sanitized_query,
            sanitized_chunks=sanitized_chunks,
            raw_llm_answer=llm_resp.content,
            final_answer=final_answer,
            citations=citations,
            masked_entity_counts=total_counts,
            restored_tokens=restored_tokens,
            model_name=llm_resp.model_name,
            latency_seconds=llm_resp.latency_seconds,
            audit_entry=audit_entry,
            audit_entries=emitted_entries,
        )
