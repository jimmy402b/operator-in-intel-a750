"""Risk-refresh schedules for selective exact training (v0.3).

The risk mask can be refreshed every step (accurate but expensive), every N steps,
only once after initialisation, or only during an early fraction of training.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

MODES = (
    "every_step",
    "every_5_steps",
    "every_20_steps",
    "every_50_steps",
    "static_after_init",
    "early_only",
)

#: mode -> refresh interval (0 means "never refresh again")
_INTERVAL = {
    "every_step": 1,
    "every_5_steps": 5,
    "every_20_steps": 20,
    "every_50_steps": 50,
    "static_after_init": 0,
    "early_only": 1,
}

EARLY_FRACTION = 0.2


@dataclass
class RiskRefreshSchedule:
    mode: str = "every_step"
    refresh_every: int = 0      # 0 = derive from mode
    refresh_after: int = -1
    seed: int = 0
    total_iterations: int = 20

    def __post_init__(self) -> None:
        if self.mode not in MODES:
            raise ValueError(f"unknown risk refresh mode {self.mode!r}; expected one of {MODES}")
        if self.refresh_every <= 0:
            self.refresh_every = max(int(_INTERVAL[self.mode]), 1)
        if self.refresh_after < 0:
            if self.mode == "static_after_init":
                self.refresh_after = 1  # only iteration 0
            elif self.mode == "early_only":
                self.refresh_after = max(1, int(math.ceil(EARLY_FRACTION * self.total_iterations)))
            else:
                self.refresh_after = int(self.total_iterations)

    # ------------------------------------------------------------------ #
    def should_refresh(self, iteration: int) -> bool:
        if iteration < 0:
            return False
        if iteration >= self.refresh_after:
            return False
        if self.mode in ("static_after_init", "early_only"):
            # refresh at the first iteration and then every `refresh_every`-th step
            # inside the allowed window
            return iteration == 0 or (
                self.mode == "early_only" and iteration % max(self.refresh_every, 1) == 0
            )
        return iteration % max(self.refresh_every, 1) == 0

    @property
    def refresh_count_bound(self) -> int:
        """Upper bound of refreshes within the run (for bookkeeping)."""
        if self.mode == "static_after_init":
            return 1
        window = min(self.refresh_after, self.total_iterations)
        if self.mode == "early_only":
            return 1 + len(range(self.refresh_every, window, self.refresh_every))
        return len(range(0, window, max(self.refresh_every, 1)))

    def as_dict(self) -> dict[str, object]:
        return {
            "mode": self.mode,
            "refresh_every": int(self.refresh_every),
            "refresh_after": int(self.refresh_after),
            "seed": int(self.seed),
            "total_iterations": int(self.total_iterations),
            "refresh_count_bound": int(self.refresh_count_bound),
        }
