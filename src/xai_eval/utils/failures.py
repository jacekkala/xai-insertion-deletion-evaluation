class FailureTracker:
    """Abort an experiment when too many images fail (prevents 'successful' empty runs)."""
 
    def __init__(self, total: int, max_fraction: float = 0.05, min_checked: int = 10):
        self.total, self.max_fraction, self.min_checked = total, max_fraction, min_checked
        self.failed = self.ok = 0
 
    def success(self):
        self.ok += 1
 
    def failure(self):
        self.failed += 1
        checked = self.failed + self.ok
        if checked >= self.min_checked and self.failed / checked > self.max_fraction:
            raise RuntimeError(
                f"Aborting: {self.failed}/{checked} images failed "
                f"(> {self.max_fraction:.0%}). Check run.log / failures.csv.")
 
    def finalize(self, expected: int | None = None):
        if self.ok == 0 and self.failed > 0:
            raise RuntimeError("All images failed; run produced no results.")
        if expected is not None and self.ok != expected:
            raise RuntimeError(f"Incomplete run: {self.ok}/{expected} images succeeded.")
 