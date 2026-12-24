"""Aggregate text report with small-cell suppression (counts 1..min_cell-1 -> '<min_cell')."""
from datetime import datetime
from pathlib import Path


class Report:
    def __init__(self, path: Path, title: str, min_cell: int = 10):
        self.path = Path(path)
        self.min_cell = min_cell
        self.lines = [title, f"Generated {datetime.now():%Y-%m-%d %H:%M}",
                      f"Counts between 1 and {min_cell - 1} are shown as <{min_cell}.", ""]

    # formatting -------------------------------------------------------------
    def n(self, x):
        x = int(x)
        return f"<{self.min_cell}" if 0 < x < self.min_cell else f"{x:,}"

    def pct(self, k, total):
        k, total = int(k), int(total)
        if 0 < k < self.min_cell:
            return f"<{self.min_cell} / {total:,}"
        return f"{k:,} / {total:,} ({100 * k / total:.1f}%)" if total else f"{k:,} / 0"

    # writing ----------------------------------------------------------------
    def h(self, title):
        self.lines += ["", "=" * 72, title, "=" * 72]
        print(f"\n{title}", flush=True)

    def line(self, text=""):
        self.lines.append(text)
        print(text, flush=True)

    def counts(self, series, total=None, top=15, label_width=45):
        """Print value counts (a pandas Series: label -> count), suppressing small cells.
        Small cells are pooled into one '(other / small cells)' row."""
        total = int(series.sum()) if total is None else int(total)
        shown = series[series >= self.min_cell].sort_values(ascending=False).head(top)
        for label, k in shown.items():
            self.line(f"   {str(label)[:label_width]:<{label_width}} {self.pct(k, total)}")
        rest = int(series.sum() - shown.sum())
        if rest:
            self.line(f"   {'(other / small cells)':<{label_width}} {self.pct(rest, total)}")

    def save(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text("\n".join(self.lines) + "\n", encoding="utf-8")
        print(f"\nReport saved to {self.path}  (share ONLY files from reports/)")
