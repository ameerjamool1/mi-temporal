"""
Runs the whole pipeline in order: all self-tests first, then the real data (TRAIN only). Stops at the first error and says
which file failed. Press Run.

  python run_all.py                 from the data already extracted (a few minutes)
  python run_all.py --from-mimic    from the beginning: also builds the cohort and reads MIMIC-IV (may take more than an hour)
"""
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
LOCAL = ROOT / "data_local"
MIMIC = [("first cohort", "1_cohort/01_build_cohort.py"), ("TRAIN / TEST split of the first cohort (LOCKED)", "1_cohort/e00_split.py"),
         ("controls with a high, stable troponin join: the final cohort", "1_cohort/01b_add_high_controls.py"),
         ("raw measurements and treatments", "2_data/w02_extract_window.py"), ("cleaning", "2_data/q01_clean.py"),
         ("raw data of the other variables", "2_data/v01_candidates.py"), ("laboratory tests and SOFA", "2_data/s01_sofa.py"),
         ("what is known about each patient before the window", "3_peernorm/x05_similarity_features.py")]
MAIN = [("cleaning of the other variables", "2_data/q02_clean_new.py"), ("PeerNorm: 30 similar patients", "3_peernorm/x10_build_peer_groups.py"),
        ("ranges", "4_abstraction/a00_ranges.py"), ("states", "4_abstraction/a01_states.py"), ("trends", "4_abstraction/a02_trends.py"),
        ("interval tables", "4_abstraction/a03_intervals_report.py"), ("patterns (KarmaLego)", "5_karmalego/b01_karmalego.py"),
        ("which stories are real", "5_karmalego/b02_stories.py"), ("do they belong to the RISE of the troponin", "5_karmalego/s03_same_start.py"),
        ("when the steps of a pattern happen", "5_karmalego/b03_timing.py"),
        ("the prediction model", "6_model/m05_with_start.py"), ("measures of success of the model", "6_model/m07_metrics.py"),
        ("first profiles, by time in the states", "7_profiles/p01_phenotypes.py"),
        ("first profiles: start, SOFA and deaths", "7_profiles/p02_profile_deaths.py"),
        ("the phenotypes, built from the patterns", "7_profiles/p03_phenotypes_by_patterns.py"), ("stories with treatments", "8_treatments/t01_treatments.py")]
EXTRA = {"3_peernorm/x05_similarity_features.py": ["--cohort", str(LOCAL / "cohort.csv"), "--split", str(LOCAL / "split.csv")]}


def main():
    steps = (MIMIC if "--from-mimic" in sys.argv else []) + MAIN
    LOCAL.mkdir(exist_ok=True)
    (ROOT / "reports").mkdir(exist_ok=True)
    t = time.time()
    tested = [s for s in steps if "--selftest" in (ROOT / "scripts" / s[1]).read_text(encoding="utf-8")]
    for title, todo in (("SELF-TEST", tested), ("REAL DATA", steps)):
        for k, (what, f) in enumerate(todo, 1):
            print(f"\n##### {title} {k}/{len(todo)}: {what} - {f}", flush=True)
            extra = ["--selftest"] if title == "SELF-TEST" else EXTRA.get(f, [])
            if subprocess.run([sys.executable, str(ROOT / "scripts" / f), *extra], cwd=ROOT).returncode:
                sys.exit(f"\nSTOPPED at {f} ({what}). The steps before it are fine. Send the text above.")
    print(f"\nALL STEPS DONE ({(time.time() - t) / 60:.0f} min). Share only files from reports/.")


if __name__ == "__main__":
    main()
