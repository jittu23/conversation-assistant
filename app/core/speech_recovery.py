"""Cancellable bounded recovery for independent speech connection epochs.

This module does not record, replay or route audio. The caller owns each
epoch's audio stream, socket cleanup and consent. The orchestrator remains
owned by the whole session, not an epoch.
"""
from __future__ import annotations

import asyncio
from dataclasses import dataclass
import time

from websockets.exceptions import ConnectionClosed, InvalidStatus


class RecoverableSpeechError(RuntimeError):
    """A recognized recoverable speech transport/device stall."""
    def __init__(self, reason):
        self.reason = reason
        super().__init__(reason)


class SpeechRecoveryExhausted(RuntimeError):
    pass


def transport_failure(exc):
    """Return a safe category for transient networking failures only."""
    if isinstance(exc, RecoverableSpeechError):
        return exc.reason
    if isinstance(exc, InvalidStatus):
        status = exc.response.status_code
        # Authentication, credits, quota and invalid config need action, not
        # a reconnect loop. Only short-lived server/network errors retry.
        return "provider_busy" if status in (408, 500, 502, 503, 504) else None
    if isinstance(exc, ConnectionClosed):
        code = exc.rcvd.code if exc.rcvd is not None else 1006
        return "connection_closed" if code in (1000, 1001, 1006, 1011, 1012, 1013) else None
    if isinstance(exc, (ConnectionError, TimeoutError, OSError)) and not isinstance(exc, PermissionError):
        return "network_unavailable"
    return None


@dataclass(frozen=True)
class RecoveryPolicy:
    max_consecutive: int = 4
    max_total: int = 12
    base_wait: float = .5
    max_wait: float = 4.
    stable_after: float = 60.

    def __post_init__(self):
        if not (0 <= self.max_consecutive <= self.max_total <= 30 and
                0 <= self.base_wait <= self.max_wait <= 15 and self.stable_after >= 0):
            raise ValueError("Invalid speech recovery policy")


class SpeechRecovery:
    def __init__(self, policy, *, on_event=None, clock=time.monotonic, sleep=asyncio.sleep):
        self.policy = policy
        self.on_event = on_event or (lambda event: None)
        self.clock = clock
        self.sleep = sleep
        self.epochs = 0
        self.reconnects = 0
        self.recoveries = 0
        self.gap_started = None
        self.gap_seconds = 0.
        self.connected_at = None
        self.consecutive = 0

    def summary(self):
        gap = self.gap_seconds
        if self.gap_started is not None:
            gap += max(0., self.clock() - self.gap_started)
        return {"speech_epochs": self.epochs, "reconnect_attempts": self.reconnects,
                "recovered_connections": self.recoveries,
                "estimated_reconnect_gap_seconds": round(gap, 3)}

    def connected(self):
        self.connected_at = self.clock()
        if self.gap_started is not None:
            self.gap_seconds += max(0., self.connected_at - self.gap_started)
            self.gap_started = None
            self.recoveries += 1
            self.on_event({"type": "speech_recovered", **self.summary()})

    async def run(self, run_epoch, should_stop):
        try:
            while not should_stop():
                self.epochs += 1
                self.connected_at = None
                try:
                    # run_epoch calls connected() only after audio starts.
                    # A normal return is allowed for graceful/test shutdown.
                    return await run_epoch()
                except RecoverableSpeechError as exc:
                    if should_stop():
                        return
                    now = self.clock()
                    if self.connected_at is not None and now - self.connected_at >= self.policy.stable_after:
                        self.consecutive = 0
                    if self.gap_started is None:
                        self.gap_started = now
                    if (self.consecutive >= self.policy.max_consecutive or
                            self.reconnects >= self.policy.max_total):
                        self.on_event({"type": "speech_recovery_exhausted", **self.summary(),
                                       "reason": exc.reason})
                        raise SpeechRecoveryExhausted(
                            "Speech connection could not recover within the retry limit. "
                            "Review the network or audio device and restart listening."
                        ) from exc
                    delay = min(self.policy.max_wait, self.policy.base_wait * (2 ** self.consecutive))
                    self.consecutive += 1
                    self.reconnects += 1
                    self.on_event({"type": "speech_reconnecting", "reason": exc.reason,
                                   "delay_seconds": delay, **self.summary()})
                    # The enclosing session watchdog cancels sleep/connect
                    # immediately on stop or loss of browser heartbeat.
                    await self.sleep(delay)
        finally:
            if self.gap_started is not None:
                self.gap_seconds += max(0., self.clock() - self.gap_started)
                self.gap_started = None
