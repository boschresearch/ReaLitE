# Copyright (c) 2025 Robert Bosch GmbH
# SPDX-License-Identifier: AGPL-3.0

from matplotlib.cbook import boxplot_stats


def divide_relations_by_frequency(triples_df):
    # group by relation
    triples_per_relation_df = (
        triples_df.groupby(by="relation")
        .count()
        .reset_index()
        .drop(columns=["tail"])
        .rename(columns={"head": "triples_num"})
        .sort_values(by="triples_num", ascending=False)
    )
    triples_per_relation_df["triples_percentage"] = triples_per_relation_df[
        "triples_num"
    ].apply(lambda num: round((num / len(triples_df)) * 100, 2))

    # divide df based on boxplot
    boxpl_stats = boxplot_stats(triples_per_relation_df["triples_num"])
    upper_extreme = boxpl_stats[0]["whishi"]
    upper_extreme_in_percentage = round(
        (upper_extreme / triples_per_relation_df["triples_num"].sum()) * 100, 2
    )
    print(f"Boxplot upper extreme: {upper_extreme}({upper_extreme_in_percentage}%)")

    infrequent_rel_df = triples_per_relation_df[
        triples_per_relation_df["triples_num"] <= upper_extreme
    ]
    frequent_rel_df = triples_per_relation_df[
        triples_per_relation_df["triples_num"] > upper_extreme
    ]

    return (
        infrequent_rel_df,
        frequent_rel_df,
        upper_extreme,
        upper_extreme_in_percentage,
    )
