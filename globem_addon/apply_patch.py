#!/usr/bin/env python3
"""Make TensorFlow optional in the official GLOBEM code and register the history-only baseline.

Run once from the GLOBEM repository root:  python apply_patch.py
Idempotent. It only guards imports; no algorithm logic is changed. Deep-learning algorithms still
need TensorFlow; the traditional ML algorithms (ml_*) and ml_history run without it.
"""
from __future__ import annotations

import shutil
from pathlib import Path

ROOT = Path.cwd()
HERE = Path(__file__).resolve().parent
MARK = "# [dp-audit patch]"


def patch_common_settings():
    p = ROOT / "utils" / "common_settings.py"
    s = p.read_text()
    if MARK in s:
        return "common_settings.py already patched"
    start = s.index('os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"')
    end = s.index("sys.path.append(os.path.dirname(os.path.abspath(Path(__file__))))")
    tf_block = s[start:end]
    indented = "\n".join(("    " + ln) if ln.strip() else ln for ln in tf_block.splitlines())
    guarded = (f"{MARK} TensorFlow is optional for the traditional ML algorithms\n"
               "try:\n" + indented + "\n    TF_AVAILABLE = True\n"
               "except ImportError:\n"
               "    import types as _types\n"
               "    TF_AVAILABLE = False\n"
               "    tf = _types.SimpleNamespace(data=_types.SimpleNamespace(Dataset=object))\n\n")
    s = s[:start] + guarded + s[end:]
    s = s.replace("    tf.random.set_seed(seed)\n    tf.keras.utils.set_random_seed(seed)",
                  "    if TF_AVAILABLE:\n        tf.random.set_seed(seed)\n        tf.keras.utils.set_random_seed(seed)")
    s = s.replace("tf.keras.backend.set_floatx('float64')",
                  "if TF_AVAILABLE:\n    tf.keras.backend.set_floatx('float64')")
    p.write_text(s)
    return "common_settings.py patched"


FORK_MARK = "# [dp-audit patch: fork]"


def patch_fork_start():
    """macOS starts worker processes with "spawn", which cannot see the functions GLOBEM's globalize()
    registers at runtime under random names. Use "fork", as on Linux, where GLOBEM was developed."""
    p = ROOT / "utils" / "common_settings.py"
    s = p.read_text()
    if FORK_MARK in s:
        return "fork start method already set"
    anchor = "from multiprocessing import Pool, Manager, set_start_method, get_context\n"
    if anchor not in s:
        return "WARNING: multiprocessing import line not found; fork patch skipped"
    block = (anchor + f"{FORK_MARK} macOS defaults to spawn; globalize() needs fork\n"
             "try:\n    set_start_method(\"fork\", force=True)\nexcept RuntimeError:\n    pass\n")
    p.write_text(s.replace(anchor, block, 1))
    return "fork start method set (macOS fix)"


def patch_factory():
    p = ROOT / "algorithm" / "algorithm_factory.py"
    s = p.read_text()
    if MARK in s:
        return "algorithm_factory.py already patched"
    lines = s.splitlines()
    out, dl = [], []
    for ln in lines:
        if ln.startswith("from algorithm.dl_"):
            dl.append(ln)
        else:
            out.append(ln)
    # insert guarded deep-learning imports and the history baseline right after the last ml import
    idx = max(i for i, ln in enumerate(out) if ln.startswith("from algorithm.ml_")) + 1
    block = [f"{MARK} deep-learning algorithms need TensorFlow; skip them if it is missing", "try:"]
    block += ["    " + ln for ln in dl] + ["except ImportError:", "    pass",
                                         "from algorithm.ml_history import DepressionDetectionAlgorithm_ML_history"]
    out[idx:idx] = block
    # Xu-I needs pyspark; make it optional so the other algorithms run without it
    xu = "from algorithm.ml_xu_interpretable import DepressionDetectionAlgorithm_ML_xu_interpretable"
    if xu in out:
        i = out.index(xu)
        out[i:i + 1] = ["try:", "    " + xu, "except ImportError:", "    pass"]
    s = "\n".join(out) + "\n"
    # register before the first branch of the dispatch chain
    first_if = s.index("    if (config_name.startswith(") if "    if (config_name.startswith(" in s else None
    if first_if is None:
        raise SystemExit("could not find the dispatch chain in algorithm_factory.py; register ml_history by hand")
    s = (s[:first_if] + "    if (config_name.startswith(\"ml_history\")):\n"
         "        algorithm = DepressionDetectionAlgorithm_ML_history(config_name = config_name)\n"
         + s[first_if:].replace("    if (config_name.startswith(", "    elif (config_name.startswith(", 1))
    p.write_text(s)
    return "algorithm_factory.py patched"


def patch_pipeline():
    p = ROOT / "utils" / "train_eval_pipeline.py"
    s = p.read_text()
    if MARK in s:
        return "train_eval_pipeline.py already patched"
    s = s.replace("from algorithm.dl_erm import DepressionDetectionAlgorithm_DL_erm\n",
                  f"{MARK}\ntry:\n    from algorithm.dl_erm import DepressionDetectionAlgorithm_DL_erm\n"
                  "except ImportError:\n    class DepressionDetectionAlgorithm_DL_erm:  # placeholder when TensorFlow is absent\n"
                  "        pass\n", 1)
    s = s.replace("from tensorflow.python.data.ops.dataset_ops import FlatMapDataset\n",
                  "try:\n    from tensorflow.python.data.ops.dataset_ops import FlatMapDataset\n"
                  "except ImportError:\n    class FlatMapDataset:  # placeholder when TensorFlow is absent\n        pass\n", 1)
    p.write_text(s)
    return "train_eval_pipeline.py patched"


def patch_eval_script():
    p = ROOT / "evaluation" / "model_train_eval.py"
    s = p.read_text()
    if MARK in s:
        return "model_train_eval.py already patched"
    old = "from algorithm.dl_erm import DepressionDetectionAlgorithm_DL_erm\n"
    if old not in s:
        return "model_train_eval.py: no deep-learning import found (nothing to patch)"
    s = s.replace(old, f"{MARK}\ntry:\n    from algorithm.dl_erm import DepressionDetectionAlgorithm_DL_erm\n"
                  "except ImportError:\n    class DepressionDetectionAlgorithm_DL_erm:  # placeholder when TensorFlow is absent\n"
                  "        pass\n", 1)
    p.write_text(s)
    return "model_train_eval.py patched"


def install_history():
    shutil.copy(HERE / "ml_history.py", ROOT / "algorithm" / "ml_history.py")
    for name in ("ml_history_rate", "ml_history_last"):
        shutil.copy(HERE / f"{name}.yaml", ROOT / "config" / f"{name}.yaml")
    return "ml_history algorithm and configs installed"


def use_full_data():
    """Switch global_config.yaml from the bundled sample datasets to the full INS-W_1..4."""
    p = ROOT / "config" / "global_config.yaml"
    s = p.read_text()
    sample = 'ds_keys: ["INS-W-sample_1", "INS-W-sample_2", "INS-W-sample_3", "INS-W-sample_4"]'
    full = 'ds_keys: ["INS-W_1", "INS-W_2", "INS-W_3", "INS-W_4"]'
    if f"\n  {full}" in s and f"\n  {sample}" not in s:
        return "global_config.yaml already uses the full datasets"
    s = s.replace(f"\n  # {full}", "").replace(f"\n  {sample}", f"\n  {full}")
    p.write_text(s)
    return "global_config.yaml now uses INS-W_1..INS-W_4"


if __name__ == "__main__":
    import sys
    steps = [patch_common_settings, patch_fork_start, patch_factory, patch_pipeline, patch_eval_script, install_history]
    if "--full-data" in sys.argv:
        steps.append(use_full_data)
    for f in steps:
        print(f())
