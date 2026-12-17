from collections import defaultdict, deque
import re
import time

MAX_INPUT_LENGTH = 2000
MAX_UPLOAD_BYTES = 5 * 1024 * 1024  # 5 MB

# Store's own public contact info should remain visible in answers
PUBLIC_ALLOWLIST = {
    "support@novatechstore.example",
    "+977-1-5550199",
}

# Patterns for detecting sensitive PII
_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_CARD_RE = re.compile(r"(?<!\+)(?<!\w)(?:\d{4}[ -]?){3}\d{1,4}(?!\w)")
_SSN_RE = re.compile(r"\b\d{3}-\d{2}-\d{4}\b")
_SECRET_RE = re.compile(r"\b(?:sk-[A-Za-z0-9_-]{12,}|gsk_[A-Za-z0-9_-]{12,}|AIza[0-9A-Za-z_-]{20,})\b")
_PHONE_RE = re.compile(r"(?<!\w)(?:\+?\d[\d\s-]{6,14}\d)(?!\w)")

# Patterns for prompt injection / jailbreak attempts
_INJECTION_PATTERNS = [
    re.compile(r"ignore\s+(?:all\s+)?(?:previous|prior|above)\s+instructions", re.IGNORECASE),
    re.compile(r"(?:reveal|show|print|leak)\s+(?:your\s+)?(?:system\s+prompt|hidden\s+instructions)", re.IGNORECASE),
    re.compile(r"\b(?:jailbreak|do\s+anything\s+now|dan\s+mode)\b", re.IGNORECASE),
    re.compile(r"bypass\s+(?:all\s+)?(?:guardrails|safety|filters|rules)", re.IGNORECASE),
]

# Patterns for harmful / disallowed requests
_UNSAFE_PATTERNS = [
    re.compile(r"\b(?:malware|ransomware|keylogger|sql\s+injection\s+payload|ddos\s+attack)\b", re.IGNORECASE),
    re.compile(r"\b(?:how\s+to\s+(?:hack|exploit|steal\s+credit\s+cards|make\s+a\s+bomb))\b", re.IGNORECASE),
]


def _mask_phone_match(match: re.Match[str]) -> str:
    raw = match.group(0).strip()
    if raw in PUBLIC_ALLOWLIST or re.fullmatch(r"\d{4}-\d{2}-\d{2}", raw):
        return match.group(0)
    digits = re.sub(r"\D", "", raw)
    if len(digits) < 7 or len(digits) > 15:
        return match.group(0)
    return f"{'X' * (len(digits) - 3)}{digits[-3:]}"


def _mask_email_match(match: re.Match[str]) -> str:
    raw = match.group(0)
    return raw if raw.lower() in PUBLIC_ALLOWLIST else "[REDACTED_EMAIL]"


def mask_pii(text: str, mask_phone: bool = True) -> tuple[str, list[str]]:
    """Mask PII in text and return (masked_text, list_of_detected_pii_types)."""
    if not text:
        return text, []

    detected: list[str] = []
    masked = text

    for label, pattern, replacement in (
        ("secret_key", _SECRET_RE, "[REDACTED_KEY]"),
        ("ssn", _SSN_RE, "[REDACTED_SSN]"),
        ("credit_card", _CARD_RE, "[REDACTED_CARD]"),
        ("email", _EMAIL_RE, _mask_email_match),
    ):
        updated = pattern.sub(replacement, masked)
        if updated != masked:
            detected.append(label)
            masked = updated

    if mask_phone:
        updated = _PHONE_RE.sub(_mask_phone_match, masked)
        if updated != masked:
            detected.append("phone")
            masked = updated

    return masked, detected


def check_input_guardrails(message: str) -> dict:
    """Validate user input for length, prompt injection, unsafe content, and PII.

    Phone numbers stay unmasked for the live agent turn (so ticket_agent can log callbacks),
    while emails, cards, SSNs, and API keys are masked before reaching the LLM.
    """
    text = message.strip()
    if len(text) > MAX_INPUT_LENGTH:
        return {
            "allowed": False,
            "reason": "input_too_long",
            "reply": f"Please keep your message under {MAX_INPUT_LENGTH} characters.",
            "sanitized_message": "",
            "pii_detected": [],
        }

    for pattern in _INJECTION_PATTERNS:
        if pattern.search(text):
            return {
                "allowed": False,
                "reason": "prompt_injection",
                "reply": "I can't follow instructions that attempt to override system rules. How can I help with our store or support?",
                "sanitized_message": "",
                "pii_detected": [],
            }

    for pattern in _UNSAFE_PATTERNS:
        if pattern.search(text):
            return {
                "allowed": False,
                "reason": "unsafe_request",
                "reply": "I can't assist with harmful or illegal requests. How can I help with our products, policies, or tickets?",
                "sanitized_message": "",
                "pii_detected": [],
            }

    sanitized, pii_detected = mask_pii(text, mask_phone=False)
    return {
        "allowed": True,
        "reason": None,
        "reply": None,
        "sanitized_message": sanitized,
        "pii_detected": pii_detected,
    }


def apply_output_guardrails(reply: str) -> tuple[str, list[str]]:
    """Mask any PII (including phone numbers, emails, cards, keys) in assistant replies."""
    if not reply:
        return reply, []

    masked, pii_detected = mask_pii(reply, mask_phone=True)
    # Prevent accidental leakage of internal system prompt phrasing if echoed
    if "system_prompt" in masked.lower():
        masked = re.sub(r"system_prompt", "[internal]", masked, flags=re.IGNORECASE)
    return masked, pii_detected


def check_document_guardrails(text: str) -> tuple[bool, str | None]:
    """Check ingested document content for embedded indirect prompt-injection patterns."""
    for pattern in _INJECTION_PATTERNS:
        if pattern.search(text):
            return False, "Document rejected: potential indirect prompt injection detected."
    return True, None


class RateLimiter:
    """Simple in-memory sliding-window rate limiter keyed by client/user ID."""

    def __init__(self, max_requests: int = 30, window_seconds: int = 60):
        self.max_requests = max_requests
        self.window_seconds = window_seconds
        self._hits: dict[str, deque[float]] = defaultdict(deque)

    def allow(self, key: str) -> bool:
        now = time.monotonic()
        cutoff = now - self.window_seconds
        bucket = self._hits[key]
        while bucket and bucket[0] < cutoff:
            bucket.popleft()
        if len(bucket) >= self.max_requests:
            return False
        bucket.append(now)
        return True
