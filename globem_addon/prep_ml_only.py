#!/usr/bin/env python3
"""GLOBEM data prep for the traditional-ML algorithms only (skips the deep-learning arrays).

Run from the GLOBEM repo root. Optional: --ds INS-W_1 to prepare one dataset at a time.
"""
import argparse
import os
import sys

sys.path.insert(0, os.getcwd())
from utils import path_definitions  # noqa: E402,F401
from data_loader import data_loader_ml  # noqa: E402
import yaml  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--ds", nargs="*", help="dataset keys; default: ds_keys in config/global_config.yaml")
a = ap.parse_args()
with open("config/global_config.yaml") as f:
    keys = a.ds or yaml.safe_load(f)["all"]["ds_keys"]
for k in keys:
    data_loader_ml.data_loader_raw(ds_keys_list=[k])
    print(f"prepared {k}", flush=True)
