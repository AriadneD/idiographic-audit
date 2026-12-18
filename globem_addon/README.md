# History-only baseline for GLOBEM's official pipeline

This add-on registers one extra "algorithm", `ml_history`, in the official GLOBEM code. It ignores all sensing data. For each participant it predicts their own depression rate from their training weeks (`ml_history_rate`), or their last training label (`ml_history_last`). Participants who were not seen in training get the overall training rate.

The baseline runs through GLOBEM's own data loader, split and metric code, so its score can be compared directly with the official methods.

## Add it to GLOBEM

From the root of a GLOBEM checkout (tested at commit `4f140fc`), with GLOBEM's environment active:

```bash
cp -r /path/to/idiographic-audit/globem_addon .
python globem_addon/apply_patch.py            # one time: registers ml_history
python evaluation/model_train_eval.py --config_name=ml_history_rate \
    --pred_target=dep_weekly --eval_task=single_within_user
```

After the patch, the baseline runs like any other GLOBEM algorithm.

`apply_patch.py` makes three changes and does not alter any algorithm's logic:

- It makes TensorFlow optional, because only the deep-learning algorithms need it.
- It registers `ml_history`.
- With `--full-data`, it switches `config/global_config.yaml` to the four INS-W cohorts.

## Compare with every official method

```bash
bash globem_addon/run_official.sh     # runs the traditional-ML methods plus both baselines
```

Finished algorithms are skipped on a rerun. At the end, `compare_official.py` writes `history_vs_official.csv` and `history_vs_official.md`, which hold summary statistics only.

## Notes

- **Rows:** the baseline reuses Saeb's feature list for GLOBEM's row filtering, so it uses the same rows as `ml_saeb`. Other algorithms filter rows by their own features, so their test sets can differ slightly.
- **Tuning:** GLOBEM's within-user driver tunes hyperparameters on the full data repository before splitting each person's weeks into training and test weeks. Hyperparameter selection therefore sees the test weeks. This favors the sensing algorithms, not the baseline.
- **Not run:** the deep-learning methods, which need TensorFlow 2.x and more compute.
- **Data:** GLOBEM is distributed through PhysioNet under a credentialed data use agreement. Run this only where that agreement allows.
