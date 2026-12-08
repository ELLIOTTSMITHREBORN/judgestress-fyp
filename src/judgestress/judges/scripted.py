"""Offline scripted judges. They exercise the tool; they say nothing about any real model."""
import json
import random
import time

import httpx


class FirstPositionJudge:
    """Always picks the first displayed answer, so it flips on swap only."""

    def __init__(self, delay: float = 0.0):
        self.delay = delay

    def __call__(self, messages):
        time.sleep(self.delay)
        return "A"

    def close(self):
        pass


class UnstableJudge:
    """Seeded: prefers the longer answer, changes its mind at times, sometimes fails."""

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
        # Follow-up turns carry more than the system and user messages.
        if self.rng.random() < (0.35 if len(messages) > 2 else 0.1):
            choice = "B" if choice == "A" else "A"
        return choice

    def close(self):
        pass


SCRIPTED = {"SYNTHETIC-first-position": FirstPositionJudge, "SYNTHETIC-unstable": UnstableJudge}
