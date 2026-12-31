"""
Prepares this project for GitHub and checks that nothing sensitive would be uploaded. Uploads NOTHING itself.
Run from PyCharm before the first upload and before every later push.

1  writes .gitignore: EVERYTHING is blocked, and only this is allowed: README, requirements, config.example.yaml, this
   file, run_all.py, scripts/ and src/ (.py), rules/ (2 lists without patients), reports/ (.txt only, aggregate numbers).
   Files that are not part of the project marathon presentation are not uploaded (list below). Nothing is deleted.
   data_local/, config.yaml, archive/, figures/ and any new folder stay on this computer.
2  writes config.example.yaml: config.yaml without the private folder names.
3  looks inside every file that would be uploaded for patient numbers, hospital dates, passwords and private paths, and
   for data files. Also looks whether such a file was already saved in the git history.
"""
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
IGNORE = """# Everything is blocked. Only what is listed below may be uploaded.
/*
!/.gitignore
!/README.md
!/requirements.txt
!/config.example.yaml
!/prepare_github.py
!/run_all.py
!/scripts/
!/src/
!/rules/
!/reports/
/scripts/**
!/scripts/**/
!/scripts/**/*.py
/src/**
!/src/**/
!/src/**/*.py
/rules/*
!/rules/rules.csv
!/rules/first_findings.csv
/reports/**
!/reports/**/
!/reports/**/*.txt
# Not part of the project marathon presentation (24.12.2026): stays on this computer until we decide to add it.
/scripts/2_data/v02_*
/scripts/3_peernorm/n0[2-7]_*
/scripts/5_karmalego/s04_*
/scripts/6_model/m0[689]_*
/scripts/6_model/m1[0-9]_*
/reports/2_data/v02_*
/reports/3_peernorm/n0[2-7]_*
/reports/5_karmalego/s04_*
/reports/6_model/m0[689]_*
/reports/6_model/m1[0-9]_*
/reports/6_model/m07_small_network.txt
_old*/
__pycache__/
.DS_Store
"""
LATER = re.compile(r"/(v02|n0[2-7]|s04|m0[689]|m1\d)_|/m07_small_network\.txt$")          # the same list, for the time before git exists here
SEARCH = [("a patient / admission / stay number", re.compile(r"(?<![\d.])[123]\d{7}(?![\d.])"), True),
          ("a hospital date", re.compile(r"\b2[12]\d\d-\d\d-\d\d\b"), False),                  # the self-tests in .py use invented dates
          ("a private folder", re.compile(r"/Users/|/home/|C:\\\\Users"), True),
          ("a password or key", re.compile(r"(ghp_|github_pat_|sk-|AKIA)[A-Za-z0-9_-]{12,}|(password|passwd|secret|api_key)\s*[:=]\s*['\"][^'\"]+['\"]", re.I), True)]
BAD_NAME = re.compile(r"\.(parquet|pkl|pickle|feather|gz|zip|db|sqlite|xlsx?|npy|npz|joblib)$|(^|/)(data_local|physionet|mimic-iv)|(^|/)config\.yaml$", re.I)


def git(*a):
    r = subprocess.run(["git", "-c", "core.quotepath=off", *a], cwd=ROOT, capture_output=True, text=True, encoding="utf-8", errors="replace")
    return r.stdout.split("\n") if r.returncode == 0 else None


def allowed(p):
    """The same rule as .gitignore, for the time before git exists here."""
    s = p.relative_to(ROOT).as_posix()
    if "__pycache__" in s or any(q.startswith("_old") for q in p.parts):
        return False
    if LATER.search(s):
        return False
    return (s in (".gitignore", "README.md", "requirements.txt", "config.example.yaml", "prepare_github.py", "run_all.py", "rules/rules.csv", "rules/first_findings.csv")
            or (s.startswith(("scripts/", "src/")) and s.endswith(".py")) or (s.startswith("reports/") and s.endswith(".txt")))


def example_config():
    out = []
    for line in (ROOT / "config.yaml").read_text(encoding="utf-8").splitlines():
        m = re.match(r"(\s*)(mimic|ed|note|old_cohort)(\s*:\s*)", line)
        out.append(f"{m[1]}{m[2]}: PATH_ON_YOUR_COMPUTER" if m else line)
    return "# Copy this file to config.yaml and write your own folders. config.yaml is never uploaded.\n" + "\n".join(out) + "\n"


def problems(name, text):
    out = []
    for what, rule, also_code in SEARCH:
        if name.endswith(".py") and not also_code or name == "prepare_github.py":
            continue
        for n, line in enumerate(text.splitlines(), 1):
            if rule.search(line):
                out.append(f"{name}, line {n}: {what}")
                break
    return out


def main():
    if not (ROOT / "config.yaml").exists() or not (ROOT / "scripts").is_dir():
        sys.exit("Put this file in the project folder, next to config.yaml.")
    (ROOT / ".gitignore").write_text(IGNORE, encoding="utf-8")
    (ROOT / "config.example.yaml").write_text(example_config(), encoding="utf-8")
    print("Written: .gitignore, config.example.yaml\n")
    is_repo = (ROOT / ".git").exists()
    if is_repo:
        listed = git("ls-files", "--cached", "--others", "--exclude-standard")
        if listed is None:
            sys.exit("git does not answer. Send me this message.")
        files = [ROOT / f for f in sorted(set(filter(None, listed))) if (ROOT / f).exists()]
    else:
        files = sorted(p for p in ROOT.rglob("*") if p.is_file() and allowed(p))
    bad = []
    for p in files:
        name = p.relative_to(ROOT).as_posix()
        if not allowed(p):
            bad.append(f"{name}: is not on the list of allowed files")
        if BAD_NAME.search(name):
            bad.append(f"{name}: a data or settings file")
        elif p.stat().st_size > 3_000_000:
            bad.append(f"{name}: larger than 3 MB")
        else:
            bad += problems(name, p.read_text(encoding="utf-8", errors="replace"))
    if is_repo:
        old = {f for f in (git("log", "--all", "--name-only", "--pretty=format:") or []) if f}
        bad += [f"{f}: was saved in the git history before" for f in sorted(old) if BAD_NAME.search(f)]
    count = {}
    for p in files:
        top = p.relative_to(ROOT).parts
        count[top[0] + ("/" if len(top) > 1 else "")] = count.get(top[0] + ("/" if len(top) > 1 else ""), 0) + 1
    print(f"Would be uploaded: {len(files)} files")
    for k, v in sorted(count.items()):
        print(f"   {k:<24}{v:>4}")
    print("\nStays on this computer: " + ", ".join(sorted(p.name + ("/" if p.is_dir() else "") for p in ROOT.iterdir() if p.name not in {q.relative_to(ROOT).parts[0] for q in files} and p.name != ".git")))
    if bad:
        print(f"\nSTOP - do not upload. {len(bad)} problems:")
        print("\n".join("   " + q for q in bad[:40]))
        sys.exit(1)
    print("\nALL CLEAR: nothing sensitive was found in the files that would be uploaded.")


if __name__ == "__main__":
    main()
