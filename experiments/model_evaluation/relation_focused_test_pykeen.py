# Copyright (c) 2025 Robert Bosch GmbH
# SPDX-License-Identifier: AGPL-3.0

import pathlib
import torch
from experiments.data_analysis_utils import divide_relations_by_frequency
from experiments.datasets.yago15k import YAGO15KLiteral
from pykeen.evaluation import RankBasedEvaluator
import os
from experiments.model_evaluation.trained_model_search_utils import (
    BEST_RUNS_OUTPUT_CSV,
    fetch_trained_models,
)
import pandas as pd

HERE = pathlib.Path(__file__).resolve().parent

YAGO15K_RELS_WITH_HIGH_LITERAL_CORR = [
    "dealsWith",
    "hasAcademicAdvisor",
    "hasNeighbor",
    "influences",
    "isConnectedTo",
    "isInterestedIn",
    "isLocatedIn",
    "isMarriedTo",
]

YAGO15K_SYMMETRIC_RELS = [
    "dealsWith",
    "isMarriedTo",
    "hasNeighbor",
    "isConnectedTo",
]

DATASET_CLASS_TO_EVALUATE = YAGO15KLiteral  # assume same dataset for all trained models
OUTPUT_CSV_PATH = (
    HERE
    / "trained_model_tests"
    / "test_with_relation_filter_pykeen"
    / "test_results.csv"
)


if __name__ == "__main__":
    os.makedirs(os.path.dirname(OUTPUT_CSV_PATH), exist_ok=True)

    model_paths, model_names, dataset_names, training_loops = fetch_trained_models(
        BEST_RUNS_OUTPUT_CSV,
        model_filter=[
            "transerealite",
            "distmultrealite",
            "rotaterealite",
            "tuckerrealite",
            "complexrealite",
        ],
    )
    models = [torch.load(model_path) for model_path in model_paths]

    dataset = DATASET_CLASS_TO_EVALUATE(create_inverse_triples=False)

    # Get triples to test
    testing_triples = dataset.testing.mapped_triples
    training_triples = dataset.training.mapped_triples
    validation_triples = dataset.validation.mapped_triples

    rel_ids_in_test_set = set(testing_triples[:, 1].tolist())

    id_to_relation = {v: k for k, v in dataset.relation_to_id.items()}
    relation_ids = list(dataset.relation_to_id.values())

    training_mapped_triples_df = pd.DataFrame(
        training_triples, columns=["head", "relation", "tail"]
    )

    (
        infrequent_rel_df,
        frequent_rel_df,
        frequency_triples_threshold,
        frequency_triples_threshold_perc,
    ) = divide_relations_by_frequency(
        training_mapped_triples_df,
    )

    infrequent_relations = infrequent_rel_df["relation"].values.tolist()
    frequent_relations = frequent_rel_df["relation"].values.tolist()
    high_literal_corr_rels = [
        dataset.relation_to_id[f"<{label}>"]
        for label in YAGO15K_RELS_WITH_HIGH_LITERAL_CORR
    ]
    low_literal_corr_rels = [
        id for id in relation_ids if id not in high_literal_corr_rels
    ]
    symmetric_rels = [
        dataset.relation_to_id[f"<{label}>"] for label in YAGO15K_SYMMETRIC_RELS
    ]
    asymmetric_rels = [id for id in relation_ids if id not in symmetric_rels]

    relation_lists = [[value] for value in high_literal_corr_rels]
    relation_list_ids = high_literal_corr_rels
    relation_list_labels = [
        id_to_relation[relation_id] for relation_id in high_literal_corr_rels
    ]

    relation_lists += [
        infrequent_relations + frequent_relations,
        infrequent_relations,
        frequent_relations,
        high_literal_corr_rels,
        low_literal_corr_rels,
        symmetric_rels,
        asymmetric_rels,
    ]
    relation_list_ids += [None] * 7
    relation_list_labels += [
        "all_test_triples",
        "infrequent_rels",
        "frequent_rels",
        "high_literal_corr_rels",
        "low_literal_corr_rels",
        "symmetric_rels",
        "asymmetric_rels",
    ]

    evaluator = RankBasedEvaluator()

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
        "num_training_triples": [],
        "num_testing_triples": [],
    }
    best_model_per_rel = {}
    for relation_list, relation_list_id, relation_list_label in zip(
        relation_lists, relation_list_ids, relation_list_labels
    ):
        print(relation_list_label)
        relation_list = [rel for rel in relation_list if rel in rel_ids_in_test_set]
        if len(relation_list) == 0:
            continue

        num_training_triples_with_rel = len(
            [triple for triple in training_triples if triple[1] in relation_list]
        )
        num_testing_triples_with_rel = len(
            [triple for triple in testing_triples if triple[1] in relation_list]
        )

        for model, model_path, training_loop in zip(
            models, model_paths, training_loops
        ):
            model_name = model.__class__.__name__

            results = evaluator.evaluate(
                restrict_relations_to=relation_list,
                model=model,
                mapped_triples=testing_triples,
                pre_filtered_triples=False,
                additional_filter_triples=[
                    training_triples,
                    validation_triples,
                ],
                device=torch.device("cuda" if torch.cuda.is_available() else "cpu"),
            )
            mrr = round(results.get_metric("both.mrr"), 4)
            mr = round(results.get_metric("both.mr"), 4)
            hits_at_1 = round(results.get_metric("both.hits_at_1"), 4)
            hits_at_3 = round(results.get_metric("both.hits_at_3"), 4)
            hits_at_10 = round(results.get_metric("both.hits_at_10"), 4)

            model_info_dict["model"].append(model_name)
            model_info_dict["MRR"].append(mrr)
            model_info_dict["MR"].append(mr)
            model_info_dict["HITS@1"].append(hits_at_1)
            model_info_dict["HITS@3"].append(hits_at_3)
            model_info_dict["HITS@10"].append(hits_at_10)
            model_info_dict["relation_label"].append(relation_list_label)
            model_info_dict["relation_id"].append(relation_list_id)
            model_info_dict["dataset"].append(dataset_names[0])
            model_info_dict["num_training_triples"].append(
                num_training_triples_with_rel
            )
            model_info_dict["num_testing_triples"].append(num_testing_triples_with_rel)

            model_evaluation_df = pd.DataFrame(model_info_dict)
            model_evaluation_df.to_csv(OUTPUT_CSV_PATH, index=False)

    model_evaluation_df = pd.DataFrame(model_info_dict)
    model_evaluation_df.to_csv(OUTPUT_CSV_PATH, index=False)
