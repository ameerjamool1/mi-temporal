# mi_temporal

Temporal Phenotyping of Acute Myocardial Injury in Critically Ill Patients (MIMIC-IV 3.1).

**Analysis window:** [max(ICU admission, t0−15h), t0−3h). t0 = blood draw of the defining troponin test.

## Setup (once)
1. **Access to the data.** Everyone who runs this needs their OWN approved PhysioNet account for MIMIC-IV 3.1 (and MIMIC-IV-ED,
   MIMIC-IV-Note where the cohort uses them) and their own download. Patient data are never passed from one of us to the other.
2. Open this folder as a PyCharm project, with a Python 3.10+ interpreter.
3. `pip install -r requirements.txt`
4. Copy `config.example.yaml` to `config.yaml` and write your own folders in it. `config.yaml` is never uploaded.

## Working together
- Pull before you start. Work in a branch of your own, and merge through a pull request that the other one has read.
- Before every push run `python prepare_github.py`. Push only after `ALL CLEAR`.
- The cohort and the TRAIN / TEST split are fixed by the code (seed 2026): both of us must get 708 cases / 1,849 controls.
- **Nobody opens the TEST patients** before we decide to, together, once.

## Running (from the project folder, in order)
| # | command | makes |
|---|---|---|
| 1 | `python scripts/01_build_cohort.py` | cohort (708 cases / 1,849 controls) |
| 2 | `python scripts/03b_windows_eda/e00_split.py` | TRAIN / TEST split – LOCKED |
| 3 | `python scripts/03b_windows_eda/w02_extract_window.py` | raw measurements and treatments, 36 h before t0 |
| 4 | `python scripts/03b_windows_eda/q01_clean.py` | clean measurements and treatments |
| 5 | `python scripts/x_peer_reference/x05_similarity_features.py --cohort data_local/cohort.csv` | patient features known before the window |
| 6 | `python scripts/x_peer_reference/x10_build_peer_groups.py` | peer group of every TRAIN patient |
| 7 | `python scripts/c_variables/v01_candidates.py` | raw data of the new variables and treatments (reads MIMIC, once) |
| 8 | `python scripts/03b_windows_eda/q02_clean_new.py` | clean DBP, rhythm, urine, sedation, ventilation, dose changes |
| 9 | `python scripts/a_abstraction/a00_ranges.py` | ranges (thirds): PeerNorm (P) and fixed (F) |
| 10 | `python scripts/a_abstraction/a01_states.py` | states BELOW / WITHIN / ABOVE |
| 11 | `python scripts/a_abstraction/a02_trends.py` | trends INC / STABLE / DEC |
| 12 | `python scripts/a_abstraction/a03_intervals_report.py` | interval tables of the six concepts (BP joined), treatments apart |
| 13 | `python scripts/b_karmalego/b01_karmalego.py` | KarmaLego patterns and stories, by who started first |
| 14 | `python scripts/b_karmalego/b02_stories.py` | which stories hold: second half of the patients, severity, onset, order |
| 15 | `python scripts/c_model/m01_model.py` | prediction: everything simple, without and with the stories |
| 16 | `python scripts/c_model/m02_ladder.py` | the same from models that know less |
| 17 | `python scripts/d_phenotypes/p01_phenotypes.py` | profiles of the injured patients |

`python scripts/run_peers.py` runs steps 5-6 (only if the window start or the cohort changes).
`python scripts/run_all.py` runs steps 8-14 in order: self-tests first, stops at the first error and names the file.
The window, the lists of variables, limits, gaps and the range are in one place: `scripts/a_abstraction/a_common.py`.

Descriptive, not needed by later steps: `e01_table1.py`, `e02_figures.py` (still on the old window
[t0−6h, t0) – to be updated), `w03_variable_scan.py`, `a04_look.py` (one patient).
Used by other scripts, not run directly: `x01_peer_reference.py`, `x07_similarity_score.py`, `a_common.py`.

## Folders
`src/` shared code · `scripts/` pipeline · `rules/` literature thresholds · `reports/`, `figures/` aggregate output ·
`data_local/` patient data · `archive/` old experiments (x1-x5 led to the present definitions), kept for the record, not run

## Privacy rule
Patient-level data stays in `data_local/` and never leaves the computer.
Only files from `reports/` (aggregate; counts < 10 are hidden) are shared.
The TEST split is not used until the final evaluation.
