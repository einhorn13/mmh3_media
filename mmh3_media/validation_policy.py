"""One MMH3 validation policy: Strict blocks known incompatibilities, Permissive warns.

Checks describe *what* they found as a :class:`ValidationIssue`; this module alone
decides whether that stops execution. Technically impossible states (``FATAL``)
block in both policies. User-selected values are never corrected here: a
Permissive run passes the requested combination through unchanged.

The server defaults to Strict and can be configured with ``MMH3_VALIDATION_POLICY``.
Browser settings can choose a mode per prompt. Each ComfyUI prompt keeps its
resolved policy from submission through execution.
"""
from __future__ import annotations

import logging
import os
import threading
import time
from collections import deque
from collections.abc import Iterable
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from enum import Enum
from typing import Any

from .errors import MMH3CompatibilityError, MMH3ResourceError

LOGGER = logging.getLogger(__name__)

STRICT = "strict"
PERMISSIVE = "permissive"
POLICIES = (STRICT, PERMISSIVE)
ENV_VAR = "MMH3_VALIDATION_POLICY"
PROMPT_POLICY_KEY = "mmh3_validation_policy"
TOAST_EVENT = "mmh3.validation"
_RECENT_LIMIT = 50


class Severity(str, Enum):
    FATAL = "fatal"                  # execution is technically impossible
    COMPATIBILITY = "compatibility"  # known incompatibility / off-training combination
    WARNING = "warning"              # unconfirmed or experimental combination
    INFO = "info"                    # recommendation or baseline note


@dataclass(frozen=True)
class ValidationIssue:
    severity: Severity
    code: str
    message: str
    subject: str = ""

    def as_dict(self) -> dict[str, Any]:
        return {"severity": self.severity.value, "code": self.code, "message": self.message,
                "subject": self.subject}


_lock = threading.Lock()
_override: str | None = None
_prompt_policy: ContextVar[str | None] = ContextVar("mmh3_prompt_validation_policy", default=None)
_recent: deque[dict[str, Any]] = deque(maxlen=_RECENT_LIMIT)


def normalize_policy(value: Any) -> str:
    text = str(value or "").strip().lower()
    if text not in POLICIES:
        raise MMH3ResourceError(f"Validation policy must be one of {POLICIES}; got {value!r}")
    return text


def configured_policy() -> str:
    with _lock:
        if _override is not None:
            return _override
    try:
        return normalize_policy(os.environ.get(ENV_VAR) or STRICT)
    except MMH3ResourceError:
        LOGGER.warning("Ignoring invalid %s=%r; using strict", ENV_VAR, os.environ.get(ENV_VAR))
        return STRICT


def current_policy() -> str:
    return _prompt_policy.get() or configured_policy()


@contextmanager
def use_prompt_policy(policy: str):
    token = _prompt_policy.set(policy)
    try:
        yield
    finally:
        _prompt_policy.reset(token)


class ValidationPolicyFingerprint:
    """Partition a node's ComfyUI output cache by the queued policy."""

    @classmethod
    def fingerprint_inputs(cls, **_kwargs):
        return current_policy()


def set_policy(value: Any) -> str:
    """Set the runtime policy; ``None`` returns to the environment/default."""
    global _override
    policy = None if value is None else normalize_policy(value)
    with _lock:
        _override = policy
    return configured_policy()


def is_blocking(issue: ValidationIssue, policy: str | None = None) -> bool:
    policy = normalize_policy(policy) if policy else current_policy()
    if issue.severity is Severity.FATAL:
        return True
    return issue.severity is Severity.COMPATIBILITY and policy == STRICT


def _publish(issues: list[ValidationIssue], policy: str, logger: logging.Logger | None = None) -> None:
    if not issues:
        return
    stamp = time.time()
    with _lock:
        for issue in issues:
            _recent.append({**issue.as_dict(), "policy": policy, "time": stamp})
    for issue in issues:
        level = logging.INFO if issue.severity is Severity.INFO else logging.WARNING
        (logger or LOGGER).log(level, "MMH3 %s [%s] %s", issue.severity.value, issue.code, issue.message)
    try:
        from server import PromptServer  # type: ignore

        PromptServer.instance.send_sync(TOAST_EVENT, {
            "policy": policy, "issues": [i.as_dict() for i in issues if i.severity is not Severity.INFO]})
    except Exception:
        # Foreign boundary: no server (tests/CLI) or an older PromptServer. The log above remains.
        pass


def enforce(issues: Iterable[ValidationIssue | None], *, policy: str | None = None,
            logger: logging.Logger | None = None) -> tuple[ValidationIssue, ...]:
    """Raise for blocking issues; report and return the rest unchanged.

    All blocking messages are combined so one run shows every reason. Strict
    failures name the Permissive escape hatch; FATAL ones do not.
    """
    active = normalize_policy(policy) if policy else current_policy()
    found = [issue for issue in issues if issue is not None]
    blocking = [issue for issue in found if is_blocking(issue, active)]
    if blocking:
        message = "; ".join(issue.message for issue in blocking)
        if any(issue.severity is Severity.FATAL for issue in blocking):
            raise MMH3ResourceError(message)
        raise MMH3CompatibilityError(
            message + " (MMH3 validation policy is Strict; switch Settings › MMH3 › Validation policy "
            "to Permissive to run this combination as an experiment)",
            issues=tuple(blocking))
    remaining = tuple(found)
    _publish(list(remaining), active, logger)
    return remaining


def check(condition: bool, severity: Severity, code: str, message: str, subject: str = "") -> ValidationIssue | None:
    """Return an issue when ``condition`` holds (for building an ``enforce`` list)."""
    return ValidationIssue(severity, code, message, subject) if condition else None


def compatibility(code: str, message: str, subject: str = "") -> tuple[ValidationIssue, ...]:
    """Enforce a single COMPATIBILITY issue now."""
    return enforce((ValidationIssue(Severity.COMPATIBILITY, code, message, subject),))


def warn(code: str, message: str, subject: str = "", logger: logging.Logger | None = None) -> None:
    """Report an experimental-but-runnable combination (never blocks)."""
    enforce((ValidationIssue(Severity.WARNING, code, message, subject),), logger=logger)


def recent_issues() -> list[dict[str, Any]]:
    with _lock:
        return list(_recent)


def policy_status() -> dict[str, Any]:
    with _lock:
        override = _override
    return {"policy": configured_policy(), "source": "runtime" if override else
            ("environment" if os.environ.get(ENV_VAR) else "default"),
            "policies": list(POLICIES), "recent": recent_issues()}


__all__ = [
    "ENV_VAR", "PERMISSIVE", "POLICIES", "STRICT", "Severity", "ValidationIssue",
    "check", "compatibility", "current_policy", "enforce", "is_blocking", "normalize_policy",
    "policy_status", "recent_issues", "set_policy", "warn",
]
