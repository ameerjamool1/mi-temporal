"""
Runs the pattern pipeline in order: all self-tests first, then the real data. Stops at the first error and
says which file failed. Press Run in PyCharm, or run any of the files alone.

Before the first time: v01_candidates.py must have been run once (reads MIMIC).
"""
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
STEPS = [("clean the new variables", "03b_windows_eda/q02_clean_new.py"),
         ("ranges", "a_abstraction/a00_ranges.py"),
         ("states", "a_abstraction/a01_states.py"),
         ("trends", "a_abstraction/a02_trends.py"),
         ("interval tables", "a_abstraction/a03_intervals_report.py"),
         ("patterns (KarmaLego)", "b_karmalego/b01_karmalego.py"),
         ("which stories hold", "b_karmalego/b02_stories.py")]
for title, extra in (("SELF-TESTS", ["--selftest"]), ("REAL DATA", [])):
    for k, (what, f) in enumerate(STEPS, 1):
        print(f"\n##### {title} {k}/{len(STEPS)}: {what} - {f}", flush=True)
        if subprocess.run([sys.executable, str(HERE / f), *extra]).returncode:
            sys.exit(f"\nSTOPPED at {f} ({what}). The steps before it are fine. Send the red text above.")
print("\nALL STEPS DONE. Share only files from reports/.")
