
"""Shared fault-injection helper for the mock services."""


class Faults:
    """Makes the next N requests misbehave, then returns to normal."""

    def __init__(self) -> None:
        self.clear()

    def clear(self) -> None:
        self.mode = "none"
        self.times = 0
        self.delay = 3.0

    def set(self, mode: str, times: int, delay: float) -> None:
        self.mode, self.times, self.delay = mode, times, delay

    def take(self) -> str | None:
        """Return the active fault for this request (if any) and use up one count."""
        if self.mode != "none" and self.times > 0:
            self.times -= 1
            return self.mode
        return None
