# Who You Are, Not How You Feel: code for the validity profile

This repository holds the code for a meta-evaluation of digital phenotyping benchmarks. It checks whether a benchmark score measures **idiographic performance**: tracking when a person departs from their own usual level. That is different from **nomothetic performance**: ordering people by their usual level.

A model can score well on pooled metrics by recognizing who each person is and reproducing their average label. The validity profile separates the two abilities and validates itself with positive and negative controls.

## Quick start (synthetic data, no credentials needed)

```bash
pip install -r requirements.txt
python demo/make_synthetic.py
python demo/run_demo.py demo/data/identity_only.csv
python demo/run_demo.py demo/data/with_change.csv
python demo/run_demo.py demo/data/reversal.csv
```

Each run takes about 40 seconds on a laptop CPU. The three cohorts have known structure:

| File | What was planted | What the profile should report |
|---|---|---|
| `identity_only.csv` | Sensor features encode each person's usual level and nothing about change | High pooled and nomothetic CCC; idiographic CCC near 0; R1 not met |
| `with_change.csv` | A within-person signal, with weaker identity coding | R1 met on both splits, also against the block-shuffled control |
| `reversal.csv` | Strong identity coding and a within-person signal with opposite feature signs | Negative idiographic CCC: the pooled model tracks change backwards |

On `identity_only.csv`, the temporal split gives a pooled CCC of about 0.50 and an idiographic CCC of about 0.00. A leaderboard would rank this model highly, but it cannot detect any change.

## Readings

All readings use a bootstrap that resamples participants and report 95% intervals.

| Reading | Definition |
|---|---|
| Idiographic CCC | Lin's concordance of predictions and labels after centering both on each participant's mean |
| Nomothetic CCC | Lin's concordance of participant-level means; read only on held-out participants |
| R1 | Idiographic CCC and its margin over a day-shuffled control both have lower bounds above 0 |
| R1-block | As R1, against a control shuffled only within consecutive blocks of days, which keeps slower trends aligned |
| R2 | Nomothetic CCC lower bound above 0 under the subject-wise split |
| R3 | Sensing plus history beats a history-only model with the same history inputs (idiographic CCC or mean absolute error) |

A reading counts as detected when it holds at 2 or more of 3 seeds. Splits: **TP** (temporal) tests each participant's last 30% of observations with the same participants in training; **SW** (subject-wise) holds out whole participants in 5 grouped folds.

## Your own data

The profile reads a long CSV with one row per participant-occasion: `pid`, `date`, `y` and any number of feature columns whose names start with `f_`.

```bash
python demo/run_demo.py my_data.csv --B 1000
```

For the full profile, use `dpaudit.profile.run_profile` and `evaluate_profile` (three seeds, both splits, ridge or random forest).

## Repository map

| Path | Contents |
|---|---|
| `dpaudit/` | Profile, metrics, controls, loaders for PMData and CrossCheck, GLOBEM protocol helpers, synthetic cohort simulator |
| `scripts/ctrl_profile.py` | R3 against a fair history model, and the block-shuffled control |
| `scripts/contrast.py` | Within-dataset bodily-minus-affective contrast |
| `scripts/personal_profile.py` | Personalized ridge models fitted per participant |
| `scripts/seq_profile.py` | Recurrent sequence model (one GRU layer) |
| `scripts/fm_embed.py`, `scripts/fm_profile.py`, `scripts/fm_summary.py` | Pretrained time-series foundation model (Chronos-2) embeddings through the profile (PMData, CrossCheck) |
| `scripts/fm_mac.py`, `scripts/fm_pval_mac.py`, `scripts/fm_pval_cloud.py` | Foundation-model arm for LifeSnaps and GLOBEM, and bootstrap p-values for R1 |
| `scripts/sens.py`, `scripts/sens_pval.py` | Pipeline sensitivity: CrossCheck aggregation window, PMData sensor families, p-values (B = 5000) |
| `scripts/sens_mac.py` | Pipeline sensitivity for LifeSnaps sensor families and GLOBEM PHQ-4 label cutoffs |
| `scripts/power_profile.py` | Power simulations for R1 |
| `scripts/globem_pooled.py` | Four GLOBEM cohorts pooled |
| `scripts/lifesnaps_profile.py` | LifeSnaps profile |
| `scripts/cc_*.py` | CrossCheck profile, forest arm, thresholds, planted positive control |
| `globem_addon/` | Drop-in history-only baseline for GLOBEM's official pipeline |
| `results/globem_rescored_leaderboard.csv` | GLOBEM methods re-scored with idiographic metrics (summary statistics) |

## Data locations

Scripts that read credentialed data take their locations from environment variables:

| Variable | Default | Contents |
|---|---|---|
| `LIFESNAPS_DIR` | `data/lifesnaps` | LifeSnaps release folder |
| `GLOBEM_CACHE` | `data/globem_cache` | Per-cohort GLOBEM feature tables built by `dpaudit.globem_protocol` |
| `OUT_DIR` | `results` | Where summary JSON files are written |

The PMData and CrossCheck scripts take the data root as a command-line argument.

## Data

No participant data are included. Obtain each dataset from its source under its terms:

- **GLOBEM** and **LifeSnaps**: credentialed access. Keep them on an approved machine and export only summary statistics.
- **PMData**: public release.
- **CrossCheck** (smartphone arm): de-identified public release.

## Requirements

Python 3.10 or later. The main analyses used numpy 2.5, pandas 3.0, scikit-learn 1.9 and scipy 1.18. The foundation-model arm also needs `torch` and `chronos-forecasting`.

## License

MIT.

## Results files

`results/globem_rescored_leaderboard.csv` holds the re-scored GLOBEM leaderboard (summary statistics only), produced by `scripts/globem_rescore.py` from the replication cache. The official GLOBEM pipeline saves only summary scores, so idiographic metrics come from the replication's per-row predictions; the official balanced accuracy is listed beside them.
