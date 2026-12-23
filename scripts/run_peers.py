"""
Rebuilds the PeerNorm groups: x05 (patient features known BEFORE the window; reads MIMIC, several minutes), then x10
(who is similar to whom). Needed only when the start of the window or the cohort changes. Then run run_all.py.

The old files are first copied to data_local/_old_peers/. If a step fails, they are put back.
"""
import shutil
import subprocess
import sys
from pathlib import Path

import pandas as pd
import yaml

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
with open(ROOT / "config.yaml", encoding="utf-8") as f:
    LOCAL = Path(yaml.safe_load(f)["paths"]["data_local"]).expanduser()
LOCAL = LOCAL if LOCAL.is_absolute() else ROOT / LOCAL
FILES = ["similarity_features.parquet", "x10_peer_groups.parquet"]
STEPS = [("patient features (reads MIMIC, several minutes)", ["x05_similarity_features.py", "--cohort", str(LOCAL / "cohort.csv")]),
         ("self-test of the groups", ["x10_build_peer_groups.py", "--selftest"]),
         ("groups of similar patients", ["x10_build_peer_groups.py"])]


def main():
    keep = LOCAL / "_old_peers"
    keep.mkdir(exist_ok=True)
    have = [n for n in FILES if (LOCAL / n).exists()]
    for n in have:
        shutil.copy2(LOCAL / n, keep / n)
    for k, (what, args) in enumerate(STEPS, 1):
        print(f"\n##### {k}/{len(STEPS)}: {what} - {args[0]}", flush=True)
        if subprocess.run([sys.executable, str(HERE / "x_peer_reference" / args[0]), *args[1:]], cwd=ROOT).returncode:
            for n in have:
                shutil.copy2(keep / n, LOCAL / n)
            sys.exit(f"\nSTOPPED at {args[0]} ({what}). The old groups are back in place. Send the text above.")
    if FILES[1] in have:
        old, new = (pd.read_parquet(d / FILES[1]).set_index("subject_id")["control_ids"].map(set) for d in (keep, LOCAL))
        same = pd.Series([len(new[s] & old[s]) / len(new[s]) for s in new.index if s in old.index])
        print(f"\nHow much did the groups change? Of the similar patients of now, on average {100 * same.mean():.0f}% were in the old group. "
              f"Unchanged groups: {100 * sum(new[s] == old[s] for s in new.index if s in old.index) / len(same):.0f}%.")
    print("\nPEER GROUPS DONE. Now run scripts/run_all.py")


if __name__ == "__main__":
    main()
