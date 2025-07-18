# Copyright (c) 2025 Robert Bosch GmbH
# SPDX-License-Identifier: AGPL-3.0

import pathlib
import sys
from experiments.model_evaluation.trained_model_search_utils import find_best_runs

HERE = pathlib.Path(__file__).resolve().parent

DATASET = sys.argv[1]

ABLATION_RESULTS_DIR_PATH = HERE / ".." / "results" / DATASET

if __name__ == "__main__":
    find_best_runs(ABLATION_RESULTS_DIR_PATH)
