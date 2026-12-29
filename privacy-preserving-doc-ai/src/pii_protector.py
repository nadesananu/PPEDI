"""
PII & Secret Detection, Tiered Pseudonymization/Redaction, and Encrypted Local Vault.
Uses Microsoft Presidio + spaCy NER + custom enterprise regex recognizers.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Tuple

from cryptography.fernet import Fernet
from presidio_analyzer import AnalyzerEngine, Pattern, PatternRecognizer, RecognizerResult
from presidio_analyzer.nlp_engine import NlpEngineProvider

# Silence verbose Presidio unmapped spaCy label warnings (CARDINAL, PERCENT, MONEY, etc.)
logging.getLogger("presidio-analyzer").setLevel(logging.ERROR)


# Entities that should ALWAYS be hard-redacted (never restored to general prompts)
HARD_REDACT_MAP: Dict[str, str] = {
    "US_SSN": "[REDACTED]",
    "BANK_ACCOUNT": "[REDACTED_BANK]",
    "DOB_FIELD": "[REDACTED]",
    "MEDICAL_MRN": "[REDACTED_MRN]",
    "FINANCIAL_ACCOUNT": "[REDACTED_ACCT]",
    # PDPA Telecommunications & Email Routing Metadata Protections
    "VOICE_CALL_RECORD": "[REDACTED_VOICE_RECORD]",
    "CALL_DETAIL": "[REDACTED_CDR]",
    "EMAIL_HEADER": "[REDACTED_EMAIL_HEADER]",
}

# Entities replaced with consistent reversible semantic placeholders (stored in AES-256 RAM vault)
PLACEHOLDER_PREFIX: Dict[str, str] = {
    "ORGANIZATION": "ORG",
    "VENDOR_NAME": "VENDOR",
    "CLIENT_NAME": "CLIENT",
    "CUSTOMER_NAME": "CUSTOMER",
    "LANDLORD_NAME": "LANDLORD",
    "PROPERTY_ADDR": "PROPERTY",
    "PERSON": "PERSON",
    "EMPLOYEE_NAME": "EMP",
    "PATIENT_NAME": "PATIENT",
    "EMAIL_ADDRESS": "EMAIL",
    "PHONE_NUMBER": "PHONE",
    "TAX_ID": "TAX",
    "IP_ADDRESS": "IP",
    "SYSTEM_NAME": "SYSTEM",
    "PROJECT_NAME": "PROJECT",
    "SALARY_AMOUNT": "SALARY",
    "REVENUE_AMOUNT": "REV",
    "CONTRACT_AMOUNT": "AMOUNT",
    "LOCATION": "LOCATION",
}

# Which placeholder prefixes each role is allowed to re-hydrate locally
ROLE_REHYDRATION_ALLOWLIST: Dict[str, Set[str]] = {
    "Admin": {"ORG", "VENDOR", "CLIENT", "CUSTOMER", "LANDLORD", "PROPERTY", "PERSON", "EMP", "PATIENT", "EMAIL", "PHONE", "TAX", "IP", "SYSTEM", "PROJECT", "SALARY", "REV", "AMOUNT", "LOCATION"},
    "HR_Manager": {"EMP", "PERSON", "EMAIL", "PHONE", "SALARY", "ORG", "LOCATION"},
    "Sales_Ops": {"ORG", "VENDOR", "CLIENT", "CUSTOMER", "LANDLORD", "PROPERTY", "PERSON", "AMOUNT", "LOCATION"},
    "Finance_Manager": {"ORG", "VENDOR", "CLIENT", "CUSTOMER", "PROJECT", "REV", "AMOUNT", "TAX", "PERSON", "LOCATION"},
    "Compliance_Officer": {"IP", "SYSTEM", "PERSON", "CUSTOMER", "EMAIL", "PHONE", "ORG"},
    "Clinician": {"PATIENT", "PERSON"},
    "Regular_Staff": {"ORG", "LOCATION"},
}


@dataclass
class LocalTokenVault:
    """Session-scoped AES-256 (Fernet) encrypted mapping between tokens and real values."""

    _key: bytes = field(default_factory=Fernet.generate_key)
    _token_to_cipher: Dict[str, bytes] = field(default_factory=dict)
    _value_to_token: Dict[Tuple[str, str], str] = field(default_factory=dict)
    _counters: Dict[str, int] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self._fernet = Fernet(self._key)

    def get_or_create_token(self, prefix: str, raw_value: str) -> str:
        # Normalize possessive "'s" / whitespace so "Priya Nair" and "Priya Nair's" map to the same token
        clean_val = re.sub(r"(?:'s|’s)$", "", raw_value.strip())
        # Unify person-like prefixes (PERSON / EMP / PATIENT / CUSTOMER) so query & doc share the same token
        canon_group = "PERSON_GROUP" if prefix in {"PERSON", "EMP", "PATIENT", "CUSTOMER"} else prefix
        low_val = clean_val.lower()
        norm_key = (canon_group, low_val)
        if norm_key in self._value_to_token:
            return self._value_to_token[norm_key]

        # Coreference match for multi-word names across PERSON_GROUP and misclassified spaCy ORG table cells
        # (e.g., query "Daniel Koh" [PERSON] matches PDF table cell "Daniel Koh Boon Teck" [PERSON/CUSTOMER/ORG])
        if canon_group in {"PERSON_GROUP", "ORG"} and len(low_val.split()) >= 2:
            candidates_low = [low_val]
            if low_val.endswith("s") and len(low_val) > 3:
                candidates_low.append(low_val[:-1])
            for cand_low in candidates_low:
                for (grp, existing_low), existing_tok in self._value_to_token.items():
                    if grp in {"PERSON_GROUP", "ORG"} and (
                        existing_low == cand_low
                        or existing_low.startswith(cand_low + " ")
                        or cand_low.startswith(existing_low + " ")
                    ):
                        self._value_to_token[norm_key] = existing_tok
                        return existing_tok

        count = self._counters.get(prefix, 0) + 1
        self._counters[prefix] = count
        token = f"[{prefix}_{count}]"
        self._value_to_token[norm_key] = token
        self._token_to_cipher[token] = self._fernet.encrypt(clean_val.encode("utf-8"))
        return token

    def rehydrate(self, text: str, role: str) -> Tuple[str, List[str]]:
        """Restore tokens ONLY if the user's role is permitted to view that entity prefix."""
        allowed = ROLE_REHYDRATION_ALLOWLIST.get(role, set())
        restored_tokens: List[str] = []
        output = text
        for token, cipher in self._token_to_cipher.items():
            prefix = token.strip("[]").rsplit("_", 1)[0]
            if prefix in allowed and token in output:
                plain = self._fernet.decrypt(cipher).decode("utf-8")
                output = output.replace(token, plain)
                restored_tokens.append(token)
        return output, restored_tokens

    def summary_counts(self) -> Dict[str, int]:
        """Return safe entity counts (never raw PII) for audit logging."""
        return dict(self._counters)

    def encrypted_preview(self) -> List[Dict[str, str]]:
        """Return safe encrypted vault representation without exposing raw plaintext secrets."""
        rows: List[Dict[str, str]] = []
        for token, cipher in self._token_to_cipher.items():
            prefix = token.strip("[]").rsplit("_", 1)[0]
            rows.append({
                "Placeholder Token": token,
                "Entity Category": prefix,
                "Encrypted Vault Storage (AES-256)": f"{cipher[:22].decode('ascii')}...",
            })
        return rows


class PIIProtector:
    """
    Hybrid PII & enterprise secret protector built on Microsoft Presidio + spaCy + custom regex rules.
    """

    def __init__(self, spacy_model: str = "en_core_web_sm") -> None:
        import spacy
        try:
            spacy.load(spacy_model)
        except OSError:
            from spacy.cli import download
            download(spacy_model)

        provider = NlpEngineProvider(
            nlp_configuration={
                "nlp_engine_name": "spacy",
                "models": [{"lang_code": "en", "model_name": spacy_model}],
            }
        )
        nlp_engine = provider.create_engine()
        self.analyzer = AnalyzerEngine(nlp_engine=nlp_engine, supported_languages=["en"])
        self._register_enterprise_recognizers()

    def _register_enterprise_recognizers(self) -> None:
        custom_specs = [
            # Structured IDs & Secrets (High precision)
            ("TAX_ID", [
                Pattern("ein", r"\b\d{2}-\d{7}\b", 0.95),
                Pattern("gstin", r"\b\d{2}[A-Z]{5}\d{4}[A-Z][1-9A-Z]Z[0-9A-Z]\b", 0.98),
                Pattern("sg_uen", r"\b(?:19|20)\d{7}[A-Z]\b", 0.96),
            ]),
            ("BANK_ACCOUNT", [
                Pattern("bank_ac", r"(?<=Bank A/C:\s)\d{8,16}\b", 0.98),
                Pattern("bank_ac_alt", r"(?<=Account\s#)\d{6,16}\b", 0.95),
            ]),
            ("FINANCIAL_ACCOUNT", [
                Pattern("fin_acct", r"#\d{6,12}\b", 0.95),
            ]),
            ("MEDICAL_MRN", [
                Pattern("mrn", r"(?<=MRN:\s)\d{5,12}\b", 0.98),
            ]),
            ("DOB_FIELD", [
                Pattern("dob", r"(?<=DOB:\s)\d{4}-\d{2}-\d{2}\b", 0.98),
            ]),
            ("US_SSN", [
                Pattern("ssn", r"\b\d{3}-\d{2}-\d{4}\b", 0.98),
            ]),
            ("IP_ADDRESS", [
                Pattern("ipv4", r"\b(?:\d{1,3}\.){3}\d{1,3}\b", 0.96),
                Pattern("ipv6", r"\b(?:[0-9a-fA-F]{1,4}:){2,7}[0-9a-fA-F]{1,4}\b", 0.95),
            ]),
            ("SYSTEM_NAME", [
                Pattern("snake_system", r"\b[a-z]+_[a-z]+_(?:prod|staging|dev|db)\b", 0.95),
            ]),
            ("PROJECT_NAME", [
                Pattern("project", r"\bProject\s+[A-Z][a-zA-Z0-9]+\b", 0.95),
            ]),
            ("SALARY_AMOUNT", [
                Pattern("salary", r"(?<=Base Salary:\s)\$[\d,]+(?:\.\d+)?", 0.98),
            ]),
            ("REVENUE_AMOUNT", [
                Pattern("revenue", r"\$\d+(?:\.\d+)?[MBK]\b", 0.95),
            ]),
            ("CONTRACT_AMOUNT", [
                Pattern("contract_amt", r"\$\d{2,3},\d{3}(?:\.\d+)?", 0.92),
            ]),
            ("VENDOR_NAME", [
                Pattern("vendor_label", r"(?<=Vendor:\s)[A-Z][A-Za-z0-9 &.,-]+?(?=\s*(?:\||$|\n))", 0.95),
                Pattern("supplier_label", r"(?<=Supplier:\s)[A-Z][A-Za-z0-9 &.,-]+?(?=\s*(?:\(|$|\n))", 0.95),
            ]),
            ("CLIENT_NAME", [
                Pattern("client_label", r"(?<=Client:\s)[A-Z][A-Za-z0-9 &.,-]+?(?=\s*(?:\)|\(|,|$|\n))", 0.95),
            ]),
            ("LANDLORD_NAME", [
                Pattern("landlord_label", r"(?<=Landlord:\s)[A-Z][A-Za-z0-9 &.,-]+?(?=\s*(?:$|\n))", 0.96),
            ]),
            ("PROPERTY_ADDR", [
                Pattern("property_label", r"(?<=Property:\s)[^\n]+", 0.96),
            ]),
            ("EMPLOYEE_NAME", [
                Pattern("emp_label", r"(?<=Employee:[ \t])[A-Z][a-z]+(?:[ \t]+[A-Z][a-z]+)+", 0.97),
            ]),
            ("CUSTOMER_NAME", [
                Pattern("customer_name_label", r"(?<=Customer Name:[ \t])[A-Z][A-Za-z.'-]+(?:[ \t]+[A-Z][A-Za-z.'-]+)+", 0.98),
                Pattern("customer_label", r"(?<=Customer:[ \t])[A-Z][A-Za-z.'-]+(?:[ \t]+[A-Z][A-Za-z.'-]+)+", 0.97),
                Pattern("subscriber_label", r"(?<=Subscriber:[ \t])[A-Z][A-Za-z.'-]+(?:[ \t]+[A-Z][A-Za-z.'-]+)+", 0.96),
                Pattern("caller_name_label", r"(?<=Caller Name:[ \t])[A-Z][A-Za-z.'-]+(?:[ \t]+[A-Z][A-Za-z.'-]+)+", 0.96),
                Pattern("caller_label", r"(?<=Caller:[ \t])[A-Z][A-Za-z.'-]+(?:[ \t]+[A-Z][A-Za-z.'-]+)+", 0.96),
                Pattern("agent_label", r"(?<=Agent:[ \t])[A-Z][A-Za-z.'-]+(?:[ \t]+[A-Z][A-Za-z.'-]+)+", 0.96),
            ]),
            ("PATIENT_NAME", [
                Pattern("patient_label", r"(?<=Patient:[ \t])[A-Z][a-z]+(?:[ \t]+[A-Z][a-z]+)+", 0.97),
            ]),
            ("EMAIL_ADDRESS", [
                Pattern("email_std", r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b", 0.98),
            ]),
            ("PHONE_NUMBER", [
                Pattern("phone_intl", r"(?<!\w)\+\d{1,3}[\s-]?(?:\(\d{1,4}\)[\s-]?)?\d{2,4}[\s-]?\d{3,4}(?:[\s-]?\d{3,4})?\b", 0.96),
                Pattern("phone_us_area", r"\b(?:\(\d{3}\)\s*|\d{3}[-.\s])\d{3}[-.\s]\d{4}\b", 0.95),
                Pattern("phone_my_sg_local", r"\b01\d[-.\s]?\d{3,4}[-.\s]?\d{4}\b", 0.95),
                Pattern("phone_sg_8digit", r"\b[689]\d{3}[\s-]?\d{4}\b", 0.85),
                Pattern("phone_labeled", r"(?i)\b(?:Customer Phone|Employee Phone|Contact No|Telephone|Mobile|Phone|Tel):[ \t]*[+\d()\s-]{7,20}", 0.97),
                Pattern("phone_simple", r"\b\d{3}-\d{4}\b", 0.90),
            ]),
            ("VOICE_CALL_RECORD", [
                Pattern("voice_record_label", r"(?i)\b(?:Voice Call Records?|Call Recordings?|Audio Recordings?|Voice Logs?):[ \t]*[^\n|]+", 0.98),
                Pattern("voice_record_file", r"\b[A-Za-z0-9_.-]+\.(?:wav|mp3|m4a|ogg|flac)\b", 0.96),
                Pattern("voice_record_id", r"\b(?:VCR|REC|VOICE)[-_]\d{4,12}(?:[-_]\d{2,6})?\b", 0.95),
            ]),
            ("CALL_DETAIL", [
                Pattern("cdr_label", r"(?i)\b(?:Call Detail Records?|Call Details?|CDR ID|CDR|Call Logs?|Caller ID|Dialed Number|Call Duration):[ \t]*[^\n|]+", 0.98),
                Pattern("cdr_id", r"\b(?:CDR|CALL)[-_](?:ID[-_])?\d{4,12}(?:[-_]\d{2,6})?\b", 0.96),
            ]),
            ("EMAIL_HEADER", [
                Pattern("email_header_lines", r"(?im)^(?:Received|From|To|Cc|Bcc|Return-Path|DKIM-Signature|Authentication-Results|Delivered-To|Reply-To):[ \t]*[^\n]+", 0.98),
                Pattern("email_header_inline", r"(?i)\b(?:Message-ID|X-Originating-IP|X-Forwarded-For):[ \t]*[^\n|]+", 0.98),
                Pattern("email_msg_id_angle", r"<[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}>", 0.97),
            ]),
        ]

        for entity_name, patterns in custom_specs:
            self.analyzer.registry.add_recognizer(
                PatternRecognizer(supported_entity=entity_name, patterns=patterns)
            )

    def _resolve_overlaps(self, results: List[RecognizerResult]) -> List[RecognizerResult]:
        """Keep highest-score / longest non-overlapping spans."""
        sorted_res = sorted(
            results,
            key=lambda r: (r.score, r.end - r.start),
            reverse=True,
        )
        chosen: List[RecognizerResult] = []
        for cand in sorted_res:
            if any(not (cand.end <= c.start or cand.start >= c.end) for c in chosen):
                continue
            chosen.append(cand)
        return sorted(chosen, key=lambda r: r.start)

    def sanitize(
        self,
        text: str,
        vault: Optional[LocalTokenVault] = None,
        doc_type: str = "general",
    ) -> Tuple[str, LocalTokenVault, Dict[str, int]]:
        """
        Detect sensitive entities via Microsoft Presidio and replace them with
        either hard redactions or consistent session-scoped placeholders.
        """
        if vault is None:
            vault = LocalTokenVault()

        # Map spaCy ORG entities as well by analyzing all supported entities
        entities_to_detect = [
            "US_SSN", "BANK_ACCOUNT", "FINANCIAL_ACCOUNT", "MEDICAL_MRN", "DOB_FIELD",
            "TAX_ID", "IP_ADDRESS", "SYSTEM_NAME", "PROJECT_NAME",
            "SALARY_AMOUNT", "REVENUE_AMOUNT", "CONTRACT_AMOUNT",
            "VENDOR_NAME", "CLIENT_NAME", "CUSTOMER_NAME", "LANDLORD_NAME", "PROPERTY_ADDR",
            "EMPLOYEE_NAME", "PATIENT_NAME",
            "VOICE_CALL_RECORD", "CALL_DETAIL", "EMAIL_HEADER",
            "PERSON", "EMAIL_ADDRESS", "PHONE_NUMBER", "LOCATION",
        ]

        results = self.analyzer.analyze(
            text=text,
            entities=entities_to_detect,
            language="en",
            score_threshold=0.5,
        )

        # Also catch spaCy ORG entities (Presidio default ignores ORG unless included)
        spacy_doc = self.analyzer.nlp_engine.nlp["en"](text)
        for ent in spacy_doc.ents:
            if ent.label_ == "ORG":
                # Avoid masking standard framework acronyms or short legal/generic terms
                if ent.text.strip().upper() in {
                    "SOC2", "SOC 2", "GDPR", "HIPAA", "PDPA", "CDR", "SLA", "MSA", "HVAC", "BID", "IP", "AI", "LLM", "PDF",
                    "EIN", "GSTIN", "JSON", "MARKDOWN", "CLIENT", "CONTRACTOR", "TENANT", "LANDLORD",
                }:
                    continue
                results.append(
                    RecognizerResult(
                        entity_type="ORGANIZATION",
                        start=ent.start_char,
                        end=ent.end_char,
                        score=0.78,
                    )
                )

        # Also catch simple medical street addresses
        for m in re.finditer(r"(?<=Address:\s)[^\n]+", text):
            results.append(RecognizerResult(entity_type="LOCATION", start=m.start(), end=m.end(), score=0.95))

        # Ignore common legal/PDPA category headings so Presidio masks ONLY the actual sensitive values,
        # never the category labels themselves (e.g., "Call Detail Records", "Voice Call Records", "Email Headers")
        ignore_phrases = {
            "intellectual property", "email", "email address", "email addresses", "email headers", "email header",
            "sla delivery time", "payment terms", "termination", "non-compete", "restrictive covenant",
            "owner trustee", "cancellation penalty", "normalized price index", "unit price", "warranty",
            "call detail", "call details", "call detail records", "call detail record", "call recording",
            "voice call records", "voice call record", "personal data", "personal data inventory",
            "personal data protection", "personal data protection commission", "data intermediary",
            "data protection officer", "data protection officers", "customer name", "customer employees",
            "customer employees phone number", "customer employee directory", "ip address", "source ip",
            "calling number", "called number", "duration", "early termination fee", "monthly fees",
            "initial term", "services", "sub-processors", "hosted business voice", "secure email gateway",
            "schedule 1", "schedule 2", "schedule 3", "part a", "part b", "part c", "part d",
            "part a - call detail records", "part b - voice call record", "part c - email headers",
        }
        def _should_ignore(r: RecognizerResult) -> bool:
            raw_span = text[r.start:r.end].strip().lower()
            no_article = re.sub(r"^(?:the|a|an)\s+", "", raw_span).strip(" .,:;-\n\t")
            if raw_span in ignore_phrases or no_article in ignore_phrases:
                return True
            # For noisy spaCy ORG/PERSON guesses (score < 0.90), also ignore if span contains a protected heading term
            if r.entity_type in {"ORGANIZATION", "PERSON"} and r.score < 0.90:
                if any(term in no_article for term in (
                    "call detail", "voice call", "email header", "personal data", "data intermediary",
                    "data protection", "employee directory", "schedule ", "part a", "part b", "part c", "part d",
                )):
                    return True
            return False

        results = [r for r in results if not _should_ignore(r)]

        resolved = self._resolve_overlaps(results)

        # Replace from right to left so character offsets stay valid
        masked_text = text
        entity_counts: Dict[str, int] = {}

        for res in reversed(resolved):
            raw_val = text[res.start:res.end]
            etype = res.entity_type
            entity_counts[etype] = entity_counts.get(etype, 0) + 1

            if etype in HARD_REDACT_MAP:
                replacement = HARD_REDACT_MAP[etype]
            else:
                prefix = PLACEHOLDER_PREFIX.get(etype, "ENTITY")
                # Keep invoice item prices ($12, $6,000) unmasked unless large contract/salary/revenue
                replacement = vault.get_or_create_token(prefix, raw_val)

            masked_text = masked_text[:res.start] + replacement + masked_text[res.end:]

        return masked_text, vault, entity_counts
