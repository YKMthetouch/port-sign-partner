"""Stabilize demo gestures and require explicit confirmation before acceptance.

This module uses only the standard library and never communicates with hardware.
CALL, HOLD and DONE are demo labels, not standardized crane signals.

Call ``update`` for every observation, including tracking failures. A finite
confidence in [min_confidence, 1] makes an observation valid. Invalid confidence
(including NaN) cancels a candidate or pending proposal. Only a *valid* UNKNOWN
observation is neutral and clears the suppression of previously resolved labels.

Times must use one monotonic clock. Equal times are allowed; non-finite or
backwards times raise ValueError without changing state. Stability includes its
boundary, while a confirmation at its deadline is too late. Timeouts are checked
by update/respond; snapshot is a read-only view and does not advance time.
"""

from __future__ import annotations

import math


SIGNALS = frozenset({"CALL", "HOLD", "DONE"})
LABELS = SIGNALS | {"UNKNOWN"}


def _finite_number(value: float, name: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a finite number")
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must be a finite number") from exc
    if not math.isfinite(result):
        raise ValueError(f"{name} must be a finite number")
    return result


class GestureGate:
    """A synchronous proposal/confirmation gate for independent observations.

    Events contain ``kind``, ``signal`` and ``at``. A proposal also has
    ``deadline``; cancellation also has ``reason`` (signal_changed, neutral,
    tracking_lost, or an explicit application cancellation reason). Resolved labels stay suppressed
    until a valid UNKNOWN is observed. A different, unsuppressed label can still
    become a candidate. The observation cancelling a pending proposal never
    creates a new proposal in that same call.

    respond() is for fresh, synchronous UI input about the current proposal.
    The caller must discard queued confirmation input when a proposal ends;
    asynchronous confirmations need proposal correlation outside this API.
    """

    def __init__(
        self,
        stable_seconds: float = 0.6,
        confirm_timeout: float = 5.0,
        min_confidence: float = 0.6,
    ) -> None:
        stable_seconds = _finite_number(stable_seconds, "stable_seconds")
        confirm_timeout = _finite_number(confirm_timeout, "confirm_timeout")
        min_confidence = _finite_number(min_confidence, "min_confidence")
        if stable_seconds < 0:
            raise ValueError("stable_seconds must be non-negative")
        if confirm_timeout <= 0:
            raise ValueError("confirm_timeout must be positive")
        if not 0 <= min_confidence <= 1:
            raise ValueError("min_confidence must be between 0 and 1")

        self.stable_seconds = stable_seconds
        self.confirm_timeout = confirm_timeout
        self.min_confidence = min_confidence
        self._candidate: str | None = None
        self._candidate_since: float | None = None
        self._pending: str | None = None
        self._deadline: float | None = None
        self._blocked: set[str] = set()
        self._last_now: float | None = None

    def _advance(self, now: float) -> float:
        now = _finite_number(now, "now")
        if self._last_now is not None and now < self._last_now:
            raise ValueError("now must be monotonically non-decreasing")
        self._last_now = now
        return now

    def _clear_candidate(self) -> None:
        self._candidate = None
        self._candidate_since = None

    def _finish(self, kind: str, now: float, **details: str) -> dict:
        signal = self._pending
        assert signal is not None
        self._blocked.add(signal)
        self._pending = None
        self._deadline = None
        self._clear_candidate()
        return {"kind": kind, "signal": signal, "at": now, **details}

    def _expire(self, now: float) -> list[dict]:
        if self._deadline is not None and now >= self._deadline:
            return [self._finish("timeout", now)]
        return []

    def _valid_confidence(self, confidence: float) -> bool:
        try:
            value = _finite_number(confidence, "confidence")
        except ValueError:
            return False
        return self.min_confidence <= value <= 1.0

    def update(self, label: str, confidence: float, now: float) -> list[dict]:
        """Observe a label; invalid confidence means tracking is unavailable.

        Unknown label names are programming errors and raise ValueError without
        advancing the clock. UNKNOWN is the supported neutral/unknown label.
        """
        if not isinstance(label, str) or label not in LABELS:
            raise ValueError(f"label must be one of {sorted(LABELS)}")
        now = self._advance(now)
        valid = self._valid_confidence(confidence)
        events = self._expire(now)

        if self._pending is not None:
            if valid and label == self._pending:
                return events
            reason = (
                "tracking_lost" if not valid
                else "neutral" if label == "UNKNOWN"
                else "signal_changed"
            )
            events.append(self._finish("cancelled", now, reason=reason))
            if valid and label == "UNKNOWN":
                self._blocked.clear()
            return events

        if not valid:
            self._clear_candidate()
            return events
        if label == "UNKNOWN":
            self._clear_candidate()
            self._blocked.clear()
            return events
        if label in self._blocked:
            self._clear_candidate()
            return events

        if label != self._candidate:
            self._candidate = label
            self._candidate_since = now
        assert self._candidate_since is not None
        if now >= self._candidate_since + self.stable_seconds:
            self._pending = label
            self._deadline = now + self.confirm_timeout
            self._clear_candidate()
            events.append(
                {"kind": "proposal", "signal": label,
                 "at": now, "deadline": self._deadline}
            )
        return events

    def respond(self, accepted: bool, now: float) -> list[dict]:
        """Accept/reject a live proposal; ignore responses with no live proposal."""
        if not isinstance(accepted, bool):
            raise ValueError("accepted must be a bool")
        now = self._advance(now)
        events = self._expire(now)
        if events or self._pending is None:
            return events
        return [self._finish("confirmed" if accepted else "rejected", now)]

    def consume_handsign(self, now: float) -> list[dict]:
        """Resolve a fresh sign for explicit direct mode, without human consent fiction.

        The caller owns mode selection, observation freshness and audio pacing.
        Resolving here preserves the same expiry and neutral/replay suppression.
        """
        now = self._advance(now)
        events = self._expire(now)
        if events or self._pending is None:
            return events
        return [self._finish("handsign_ready", now)]

    def cancel(self, now: float, reason: str = "cancelled") -> list[dict]:
        """Cancel from the application, preserving the real reason in logs.

        A cancelled label remains suppressed until neutral is observed. An
        expired proposal produces timeout rather than a later cancellation.
        """
        if not isinstance(reason, str) or not reason:
            raise ValueError("reason must be a non-empty string")
        now = self._advance(now)
        events = self._expire(now)
        if self._pending is not None:
            events.append(self._finish("cancelled", now, reason=reason))
        else:
            self._clear_candidate()
        return events

    def snapshot(self) -> dict:
        """Return independent state data without advancing or expiring anything."""
        state = (
            "awaiting_confirmation" if self._pending is not None
            else "stabilizing" if self._candidate is not None
            else "waiting_for_neutral" if self._blocked
            else "idle"
        )
        return {
            "state": state,
            "candidate": self._candidate,
            "pending": self._pending,
            "candidate_since": self._candidate_since,
            "confirmation_deadline": self._deadline,
            "blocked_signals": sorted(self._blocked),
            "last_now": self._last_now,
        }
