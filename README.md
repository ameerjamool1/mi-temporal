# mi_temporal

**Temporal Phenotyping of Acute Myocardial Injury in Critically Ill Patients** (MIMIC-IV 3.1).
Ameer Jamool, Elias Kanboura. Advisor: Prof. Yuval Shahar, Ben-Gurion University.

What happens to the vital signs in the 12 hours **before** the troponin of an ICU patient rises, and can the order of the
events tell apart who will have an injury?

## Data and definitions
- **4,415 patients:** 708 whose troponin rises (172 from a normal value, 536 from a high one) and 3,707 whose troponin does not
  (1,849 stay normal, 1,858 stay high and stable).
- **TRAIN 2,649** (425 injured) / **TEST 1,766**. Everything below is TRAIN. TEST has not been opened.
- **Window:** [max(ICU admission, t0−15 h), t0−3 h). t0 = blood draw of the troponin test that shows the rise.
- **Six measures:** blood pressure, heart rate, respiratory rate, oxygen saturation, urine, temperature. Each becomes intervals of
  four states: low, high, rises, falls.
- **Two definitions of "expected" (thirds, 33–67%):** a fixed range for everybody, and **PeerNorm**, a range from the 30 most
  similar control patients.
- Patients are always compared with patients who **started the same way** (normal or high troponin).

## Results (TRAIN)
| | |
|---|---|
| **Patterns (KarmaLego)** | 15 stories hold with severity and SOFA made equal; 3 of them with both ranges: heart rate rises → oxygen rises → blood pressure low; respiratory rate rises → blood pressure falls → blood pressure low; respiratory rate rises → blood pressure low |
| **Prediction** | AUC 0.72 over all patients, 0.66 between patients with the same start. The patterns explain, but do not add to the prediction |
| **Profiles of the injured** | three groups on a continuum, not separate types: calm 47%, strained 41%, changes in urine 12%. Strained against calm: 44% / 27% died, odds ratio 1.72 with age and SOFA made equal (p = 0.033) |
| **With treatments** | 18 stories, as a second layer. In many patients the oxygen rises after a treatment (ventilation or more oxygen) |

These are associations, not causes. The patterns were chosen in TRAIN, so the numbers are a little too good until TEST.

## Setup (once)
1. Everyone needs their **own** approved PhysioNet account and download: MIMIC-IV 3.1 (hosp, icu), MIMIC-IV-ED 2.2,
   MIMIC-IV-Note 2.2 (discharge). Patient data are never passed from one of us to the other.
2. Python 3.10 or later: `pip install -r requirements.txt`
3. Copy `config.example.yaml` to `config.yaml` and write your own folders in it.

## Running
| | |
|---|---|
| `python run_all.py --from-mimic` | the first time: everything, from MIMIC-IV (long) |
| `python run_all.py` | again, from the data already extracted (minutes) |

Self-tests on invented data run first. It stops at the first error and names the file.

| Folder in `scripts/` | what it does |
|---|---|
| `1_cohort` | who is in the study; TRAIN / TEST split (locked, seed 2026) |
| `2_data` | measurements, treatments, laboratory tests, SOFA; cleaning |
| `3_peernorm` | the 30 similar patients of everyone. `n01` tests PeerNorm itself (run alone) |
| `4_abstraction` | numbers → states → intervals. All settings are in `a_common.py` |
| `5_karmalego` | `b01` finds the patterns, `b02` which are real, `s03` which belong to the rise of the troponin |
| `6_model` | `m05` is the final model; `m01`, `m03`, `m04` are used by it |
| `7_profiles` | the profiles of the injured patients and their deaths |
| `8_treatments` | patterns with vasopressors, fluids, transfusion, ventilation, sedation |

`rules/` literature thresholds and the 7 stories of the first search · `src/` shared code · `reports/` results, aggregate only ·
`data_local/` patient data, never shared

## Privacy
- Patient data stay in `data_local/` and never leave the computer. Counts below 10 are hidden in every report.
- Before **every** push: `python prepare_github.py`. Push only after `ALL CLEAR`. The repository is private.
- Nobody opens TEST before we all decide to, once.
