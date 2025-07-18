# Copyright (c) 2025 Robert Bosch GmbH
# SPDX-License-Identifier: AGPL-3.0

from glob import glob
import json
import pandas as pd
from experiments.data_analysis_utils import divide_relations_by_frequency
import os
import subprocess
import pathlib
import shutil
from experiments.model_evaluation.relation_focused_test_pykeen import (
    YAGO15K_RELS_WITH_HIGH_LITERAL_CORR,
    YAGO15K_SYMMETRIC_RELS,
)

HERE = pathlib.Path(__file__).resolve().parent

KGA_ENV_PYTHON_PATH = ""

MODEL_DATASET = [
    ("transe_gate", "yago15k"),
    ("complex_literal", "yago15k"),
    ("tucker_literal", "yago15k"),
    ("distmult_literal", "yago15k"),
    ("tucker", "yago15k_QHC_5"),
    ("rotate", "yago15k_QHC_4"),
    ("transe", "yago15k_QHC_4"),
    ("distmult", "yago15k_QHC_4"),
    ("complex", "yago15k_QOC_16"),
    ("tucker", "yago15k"),
    ("rotate", "yago15k"),
    ("transe", "yago15k"),
    ("distmult", "yago15k"),
    ("complex", "yago15k"),
]

METRIC_NAMES_DICT = {
    "Hits @10:": "HITS@10",
    "Hits @3:": "HITS@3",
    "Hits @1: {0}": "HITS@1",
    "Mean rank: {0}": "MR",
    "Mean reciprocal rank: {0}": "MRR",
}

KGA_DIR = HERE / ".." / ".." / "KGA"

TRAIN_TRIPLES_FILE_NAME = "train.txt"
TEST_TRIPLES_FILE_NAME = "test.txt"

OUTPUT_CSV_PATH = (
    HERE / "trained_model_tests" / "test_with_relation_filter_kga" / "test_results.csv"
)


def read_mappings_tsv(dataset_path):
    entity2id = dict()
    with open(dataset_path / "entities.dict", "r") as f:
        for line in f:
            id, entity = line.strip().split("\t")
            entity2id[entity] = int(id)

    relation2id = dict()
    id2relation = dict()
    with open(dataset_path / "relations.dict", "r") as f:
        for line in f:
            id, relation = line.strip().split("\t")
            relation2id[relation] = int(id)
            id2relation[int(id)] = relation

    return entity2id, relation2id, id2relation


def read_mappings_json(model_dir, model_name):
    entity2id = dict()
    with open(model_dir / f"{model_name}_entities.dict", "r") as f:
        entities_json = json.load(f)
        for label, id in entities_json.items():
            entity2id[label] = int(id)

    relation2id = dict()
    id2relation = dict()
    with open(model_dir / f"{model_name}_relations.dict", "r") as f:
        relations_json = json.load(f)
        for label, id in relations_json.items():
            relation2id[label] = int(id)
            id2relation[int(id)] = label

    return entity2id, relation2id, id2relation


def filter_mappings_by_labels(
    entity2id, relation2id, id2relation, entity_labels, relation_labels
):
    new_entity2id, new_relation2id, new_id2relation = {}, {}, {}

    for label, id in entity2id.items():
        if label not in entity_labels:
            continue
        new_entity2id[label] = id

    for label, id in relation2id.items():
        if label not in relation_labels:
            continue
        new_relation2id[label] = id

    for id, label in id2relation.items():
        if label not in relation_labels:
            continue
        new_id2relation[id] = label

    return new_entity2id, new_relation2id, new_id2relation


def read_triples(file_path):
    """
    Read triples and map them into ids.
    """
    triples = []
    with open(file_path) as f:
        for line in f:
            h, r, t = line.strip().split("\t")
            triples.append((h, r, t))
    return triples


if __name__ == "__main__":
    os.makedirs(os.path.dirname(OUTPUT_CSV_PATH), exist_ok=True)

    dataset_paths = []
    model_output_paths = []
    trained_model_paths = []
    trained_model_dirs = []
    original_dataset_paths = []
    temp_dataset_paths = []
    datasets = []
    output_csv_dirs = []
    for model, dataset in MODEL_DATASET:
        datasets.append(dataset)
        dataset_paths.append(KGA_DIR / f"data" / f"{dataset}")
        model_output_paths.append(KGA_DIR / "out" / f"{dataset}_{model}")

        trained_model_paths.append(
            glob(
                str(model_output_paths[-1] / "**" / "*.model"),
                recursive=True,
            )[0]
        )
        trained_model_dirs.append(os.path.dirname(str(trained_model_paths[-1])))

        original_dataset = dataset.split("_")[0]
        original_dataset_paths.append(
            pathlib.Path(os.path.dirname(dataset_paths[-1]) + "/" + original_dataset)
        )

        temp_dataset_paths.append(pathlib.Path(str(dataset_paths[-1]) + "_temp"))
        if os.path.exists(temp_dataset_paths[-1]):
            shutil.rmtree(temp_dataset_paths[-1])
        shutil.copytree(dataset_paths[-1], temp_dataset_paths[-1])

    model_info_dict = {
        "model": [],
        "MRR": [],
        "MR": [],
        "HITS@1": [],
        "HITS@3": [],
        "HITS@10": [],
        "relation_label": [],
        "relation_id": [],
        "dataset": [],
    }
    for (
        model_dir,
        temp_dataset_path,
        original_dataset_path,
        dataset_path,
        dataset,
    ) in zip(
        trained_model_dirs,
        temp_dataset_paths,
        original_dataset_paths,
        dataset_paths,
        datasets,
    ):
        model_output_name = os.path.basename(model_dir)
        if any(suffix in model_dir for suffix in ["_gate", "_literal"]):
            model = "_".join(model_output_name.split("_")[-2:])
        else:
            model = model_output_name.split("_")[-1]

        print(model, dataset)

        test_triples_out_path = temp_dataset_path / TEST_TRIPLES_FILE_NAME

        or_train_triples_path = original_dataset_path / TRAIN_TRIPLES_FILE_NAME
        or_test_triples_path = original_dataset_path / TEST_TRIPLES_FILE_NAME

        or_train_triples = read_triples(or_train_triples_path)
        or_test_triples = read_triples(or_test_triples_path)

        if any(rotate_model in model_dir for rotate_model in ["transe", "rotate"]):
            entity2id, relation2id, id2relation = read_mappings_tsv(
                dataset_path
            )  # mappings for model coming from rotate codebase
        elif any(
            tucker_model in model_dir
            for tucker_model in ["distmult", "tucker", "complex"]
        ):
            entity2id, relation2id, id2relation = read_mappings_json(
                pathlib.Path(model_dir), model
            )  # mappings for model coming from tucker codebase

        or_entity2id, or_relation2id, _ = read_mappings_tsv(
            original_dataset_path
        )  # mappings for original pre-KGA dataset

        or_entity_labels = [label for label in or_entity2id.keys()]
        or_relation_labels = [label for label in or_relation2id.keys()]

        # keep only entities and relations that are present in the original dataset
        entity2id, relation2id, id2relation = filter_mappings_by_labels(
            entity2id, relation2id, id2relation, or_entity_labels, or_relation_labels
        )

        training_triples_df = pd.DataFrame(
            or_train_triples, columns=["head", "relation", "tail"]
        )

        (
            infrequent_rel_df,
            frequent_rel_df,
            frequency_triples_threshold,
            frequency_triples_threshold_perc,
        ) = divide_relations_by_frequency(
            training_triples_df,
            None,
        )

        infrequent_relation_labels = infrequent_rel_df["relation"].values.tolist()
        frequent_relation_labels = frequent_rel_df["relation"].values.tolist()

        infrequent_relation_ids = [
            relation2id[label] for label in infrequent_relation_labels
        ]
        frequent_relation_ids = [
            relation2id[label] for label in frequent_relation_labels
        ]
        high_literal_corr_rel_ids = [
            relation2id[f"<{label}>"] for label in YAGO15K_RELS_WITH_HIGH_LITERAL_CORR
        ]
        symmetric_rel_ids = [
            relation2id[f"<{label}>"] for label in YAGO15K_SYMMETRIC_RELS
        ]

        relation_ids = list(relation2id.values())

        low_literal_corr_rel_ids = [
            id for id in relation_ids if id not in high_literal_corr_rel_ids
        ]
        asymmetric_rel_ids = [id for id in relation_ids if id not in symmetric_rel_ids]

        relation_lists = [[id] for id in high_literal_corr_rel_ids]
        relation_list_ids = [id for id in high_literal_corr_rel_ids]
        test_labels = [
            id2relation[relation_id] for relation_id in high_literal_corr_rel_ids
        ]

        relation_lists += [
            infrequent_relation_ids,
            frequent_relation_ids,
            infrequent_relation_ids + frequent_relation_ids,
            high_literal_corr_rel_ids,
            low_literal_corr_rel_ids,
            symmetric_rel_ids,
            asymmetric_rel_ids,
        ]
        relation_list_ids += [None] * 7
        test_labels += [
            "infrequent_rels",
            "frequent_rels",
            "all_test_triples",
            "high_literal_corr_rels",
            "low_literal_corr_rels",
            "symmetric_rels",
            "asymmetric_rels",
        ]

        filtered_test_triples_list = [
            [
                triple
                for triple in or_test_triples
                if triple[1] in [id2relation[id] for id in relation_list]
            ]
            for relation_list in relation_lists
        ]

        for relation_list, relation_list_id, test_label, filtered_test_triples in zip(
            relation_lists, relation_list_ids, test_labels, filtered_test_triples_list
        ):
            print(test_label)
            if len(filtered_test_triples) == 0:
                continue

            with open(test_triples_out_path, "w+") as f:
                for triple in filtered_test_triples:
                    f.write(f"{triple[0]}\t{triple[1]}\t{triple[2]}\n")

            if any(rotate_model in model_dir for rotate_model in ["transe", "rotate"]):
                cmd = [
                    KGA_ENV_PYTHON_PATH,
                    HERE / ".." / ".." / "KGA" / "rotate" / "run.py",
                    "-init",
                    f"{model_dir}",
                    "--cuda",
                    "--do_test",
                    "--data_path",
                    f"{temp_dataset_path}",
                ]
                if "gate" in model_dir:
                    cmd += ["--use_literal"]

                out_metric_name_index = -5
            elif any(
                tucker_model in model_dir
                for tucker_model in ["distmult", "tucker", "complex"]
            ):
                cmd = [
                    KGA_ENV_PYTHON_PATH,
                    HERE / "kga_tucker_eval.py",
                    "--model_output",
                    f"{model_output_name}",
                    "--model",
                    f"{model}",
                    "--dataset",
                    f"{os.path.basename(temp_dataset_path)}",
                ]

                out_metric_name_index = -2

            result = subprocess.run(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )

            out = result.stderr

            metric_lines = out.splitlines()[-5:]
            for name_from, name_to in METRIC_NAMES_DICT.items():
                metric_lines = [
                    str(line).replace(name_from, name_to) for line in metric_lines
                ]
            metric_names = [
                str(line).split(" ")[out_metric_name_index] for line in metric_lines
            ]
            metric_values = [
                str(line).split(" ")[-1].replace("'", "") for line in metric_lines
            ]

            for name, value in zip(metric_names, metric_values):
                model_info_dict[name].append(value)

            if any(
                suffix in model_dir for suffix in ["_gate", "_literal"]
            ) or dataset in ["fb15k237", "yago15k"]:
                model_info_dict["model"].append(model)
            else:
                model_info_dict["model"].append(model + "+KGA")

            model_info_dict["relation_label"].append(test_label)
            model_info_dict["relation_id"].append(relation_list_id)
            model_info_dict["dataset"].append(dataset)

            model_evaluation_df = pd.DataFrame(model_info_dict)

            model_evaluation_df.to_csv(
                OUTPUT_CSV_PATH,
                index=False,
            )

    for path in set(temp_dataset_paths):
        shutil.rmtree(path)
