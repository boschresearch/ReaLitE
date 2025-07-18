# Copyright (c) 2025 Robert Bosch GmbH
# SPDX-License-Identifier: AGPL-3.0

from glob import glob
import json
import os
import pathlib
import pandas as pd

HERE = pathlib.Path(__file__).resolve().parent

BEST_RUNS_OUTPUT_CSV = HERE / "best_runs.csv"
PIPELINE_CONFIG_OUTPUT_DIR = HERE / "pipeline_configs"

MODEL_DISPLAY_NAME = {
    "complexrealite": "ComplEx+ReaLitE",
    "distmultrealite": "DistMult+ReaLitE",
    "rotaterealite": "RotatE+ReaLitE",
    "transerealite": "TransE+ReaLitE",
    "tuckerrealite": "TuckER+ReaLitE",
    "tucker+kga": "TuckER+KGA",
    "tucker_literal": "TuckER+LiteralE",
    "distmult+kga": "DistMult+KGA",
    "distmult_literal": "DistMult+LiteralE",
    "rotate+kga": "RotatE+KGA",
    "transe+kga": "TransE+KGA",
    "transe_gate": "TransE+LiteralE",
    "complex_literal": "ComplEx+LiteralE",
    "complex+kga": "ComplEx+KGA",
    "tucker": "TuckER",
    "distmult": "DistMult",
    "transe": "TransE",
    "rotate": "RotatE",
    "complex": "ComplEx",
}


def fetch_trained_models(runs_csv_path, model_filter=None):
    runs_df = pd.read_csv(HERE / runs_csv_path)
    if model_filter:
        runs_df = runs_df[runs_df["Model"].isin(model_filter)]

    (
        model_paths,
        model_names,
        dataset_names,
        training_loops,
    ) = (
        runs_df["Model path"],
        runs_df["Model"],
        runs_df["Dataset"],
        runs_df["Training loop"],
    )

    return (
        model_paths,
        list(model_names.values),
        list(dataset_names.values),
        training_loops,
    )


def find_best_runs(ablation_path, groupby=["Dataset", "Model"], keep_emb_dim=None):
    best_pipelines_results_paths = glob(
        str(HERE / f"{ablation_path}" / "**" / "best_pipeline" / "**" / "results.json"),
        recursive=True,
    )
    best_pipeline_replicates = {
        "HPO name": [],
        "Replicate name": [],
        "Dataset": [],
        "Model": [],
        "Literal aggregation": [],
        "Training loop": [],
        "Inverse triples": [],
        "Loss function": [],
        "MRR": [],
        "Hits@1": [],
        "Hits@3": [],
        "Hits@10": [],
    }
    for results_path in best_pipelines_results_paths:
        pipeline_dir = pathlib.Path(results_path)
        while pipeline_dir.name != "best_pipeline":
            pipeline_dir = pipeline_dir.parent

        results_dir = pathlib.Path(os.path.dirname(results_path))
        replicate_name = pathlib.Path(os.path.basename(results_dir))
        hpo_dir = pathlib.Path(os.path.dirname(pipeline_dir))
        hpo_name = os.path.basename(hpo_dir)

        model_path = results_dir / "trained_model.pkl"
        pipeline_config_path = pipeline_dir / "pipeline_config.json"

        with open(pipeline_config_path, "r") as f:
            pipeline_config_json = json.load(f)
            aggregation_method = pipeline_config_json["pipeline"]["model_kwargs"].get(
                "aggregation"
            )
            training_loop = pipeline_config_json["pipeline"]["training_loop"]
            model = pipeline_config_json["pipeline"]["model"]
            try:
                inverse_triples = pipeline_config_json["pipeline"]["dataset_kwargs"][
                    "create_inverse_triples"
                ]
            except KeyError:
                inverse_triples = True
            loss_function = pipeline_config_json["pipeline"]["loss"]
            model_kwargs = pipeline_config_json["pipeline"]["model_kwargs"]
            training_kwargs = pipeline_config_json["pipeline"]["training_kwargs"]
            optimizer_kwargs = pipeline_config_json["pipeline"]["optimizer_kwargs"]
            dataset_name = pipeline_config_json["pipeline"]["dataset"]

        with open(results_path, "r") as f:
            results_json = json.load(f)
            realistic_metrics = results_json["metrics"]["both"]["realistic"]

            mrr = round(
                realistic_metrics["inverse_harmonic_mean_rank"],
                4,
            )
            hits_at_1 = round(realistic_metrics["hits_at_1"], 4)
            hits_at_3 = round(realistic_metrics["hits_at_3"], 4)
            hits_at_10 = round(realistic_metrics["hits_at_10"], 4)

        best_pipeline_replicates["HPO name"].append(hpo_name)
        best_pipeline_replicates["Replicate name"].append(replicate_name)
        best_pipeline_replicates["Dataset"].append(dataset_name)
        best_pipeline_replicates["Model"].append(model)
        best_pipeline_replicates["Literal aggregation"].append(aggregation_method)

        best_pipeline_replicates["Training loop"].append(training_loop)
        best_pipeline_replicates["Inverse triples"].append(inverse_triples)
        best_pipeline_replicates["Loss function"].append(loss_function)

        best_pipeline_replicates["MRR"].append(mrr)
        best_pipeline_replicates["Hits@1"].append(hits_at_1)
        best_pipeline_replicates["Hits@3"].append(hits_at_3)
        best_pipeline_replicates["Hits@10"].append(hits_at_10)

        for kwarg, value in (
            list(model_kwargs.items())
            + list(training_kwargs.items())
            + list(optimizer_kwargs.items())
        ):
            if kwarg not in best_pipeline_replicates:
                best_pipeline_replicates[kwarg] = []
            best_pipeline_replicates[kwarg].append(value)

        if "tucker" not in model:
            for kwarg in [
                "relation_dim",
                "dropout_0",
                "dropout_1",
                "dropout_2",
            ]:
                if kwarg not in best_pipeline_replicates:
                    best_pipeline_replicates[kwarg] = []
                best_pipeline_replicates[kwarg].append(None)

        if "Config path" not in best_pipeline_replicates:
            best_pipeline_replicates["Config path"] = []
        if "Model path" not in best_pipeline_replicates:
            best_pipeline_replicates["Model path"] = []

        best_pipeline_replicates["Config path"].append(pipeline_config_path)
        best_pipeline_replicates["Model path"].append(model_path)

    best_pipeline_replicates_df = pd.DataFrame(best_pipeline_replicates)

    if keep_emb_dim:
        best_pipeline_replicates_df = best_pipeline_replicates_df[
            best_pipeline_replicates_df["embedding_dim"] == keep_emb_dim
        ]

    best_runs_idx = best_pipeline_replicates_df.groupby(by=["HPO name"])["MRR"].idxmax()
    best_runs_df = best_pipeline_replicates_df.loc[best_runs_idx].reset_index(drop=True)

    best_runs_per_model_per_dataset_idx = best_runs_df.groupby(by=groupby)[
        "MRR"
    ].idxmax()
    best_runs_per_model_per_dataset_df = best_runs_df.loc[
        best_runs_per_model_per_dataset_idx
    ].sort_values(by=["Dataset", "MRR"])

    best_runs_per_model_per_dataset_df.to_csv(BEST_RUNS_OUTPUT_CSV, index=False)
