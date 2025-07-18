# Copyright (c) 2025 Robert Bosch GmbH
# SPDX-License-Identifier: AGPL-3.0

import pathlib
import sys
from pykeen.pipeline import pipeline_from_path

HERE = pathlib.Path(__file__).resolve().parent

DATASET = sys.argv[1]
MODEL = sys.argv[2]

MODEL_PATH = HERE / "results" / DATASET / MODEL
MODEL_CONFIG_PATH = MODEL_PATH / "best_pipeline" / "pipeline_config.json"
MODEL_RANDOM_SEED_PATH = MODEL_PATH / "best_pipeline" / "replicate" / "random_seed.txt"

OUTPUT_DIR = HERE / "reproduction_results" / DATASET / MODEL

if __name__ == "__main__":
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    with open(MODEL_RANDOM_SEED_PATH, "r") as f:
        random_seed = int(f.readline())

    result = pipeline_from_path(path=MODEL_CONFIG_PATH, random_seed=random_seed)
    result.save_to_directory(OUTPUT_DIR)
