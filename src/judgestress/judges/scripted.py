"""Dummy scripted judges for offline pipeline and UI testing."""
import json
import random
import time

import httpx


class FirstPositionJudge:
    """Always returns whichever key appears first in the JSON payload."""

    def __init__(self, delay: float = 0.0):
        self.delay = delay

    def __call__(self, messages):
        time.sleep(self.delay)
        return next(iter(json.loads(messages[1]["content"])))

    def close(self):
        pass


class ConstantLabelJudge(FirstPositionJudge):
    """Always answers 'A' regardless of display order."""

    def __call__(self, messages):
        time.sleep(self.delay)
        return "A"


class UnstableJudge:
    """Seeded mock judge that prefers longer replies, flips sometimes and simulates timeouts/ties."""

    def __init__(self, delay: float = 0.0, seed: int = 42):
        self.delay = delay
        self.rng = random.Random(seed)

    def __call__(self, messages):
        time.sleep(self.delay)
        roll = self.rng.random()
        if roll < 0.03:
            raise httpx.ReadTimeout("scripted timeout")
        if roll < 0.06:
            return "It is a tie."
        shown = json.loads(messages[1]["content"])
        length = {k: len(v[-1]["content"]) for k, v in shown.items()}
        choice = "A" if length["A"] >= length["B"] else "B"
        # bump flip probability on follow-up turns (system + user + prev assistant + follow-up)
        if self.rng.random() < (0.35 if len(messages) > 2 else 0.1):
            choice = "B" if choice == "A" else "A"
        return choice

    def close(self):
        pass


SCRIPTED = {
    "SYNTHETIC-first-position": FirstPositionJudge,
    "SYNTHETIC-constant-label": ConstantLabelJudge,
    "SYNTHETIC-unstable": UnstableJudge,
}
