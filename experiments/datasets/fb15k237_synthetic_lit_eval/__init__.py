# Copyright (c) 2025 Robert Bosch GmbH
# SPDX-License-Identifier: AGPL-3.0

# -*- coding: utf-8 -*-

"""Get triples from the FB15k-237 dataset with literals."""

import pathlib

__all__ = [
    "FB15K237_TRAIN_PATH",
    "FB15K237_TEST_PATH",
    "FB15K237_VALIDATE_PATH",
    "FB15K237_LITERALS_PATH",
    "FB15K237Literal",
]

import numpy as np
from pykeen.datasets import NumericPathDataset
from pykeen.triples import TriplesNumericLiteralsFactory
from pykeen.utils import minmax_normalize

HERE = pathlib.Path(__file__).resolve().parent

FB15K237_TRAIN_PATH = HERE.joinpath("train.txt")
FB15K237_TEST_PATH = HERE.joinpath("test.txt")
FB15K237_VALIDATE_PATH = HERE.joinpath("valid.txt")
FB15K237_LITERALS_PATH = HERE.joinpath("numerical_literals.txt")


class FB15K237SyntheticLiteralEvaluation(NumericPathDataset):
    training: TriplesNumericLiteralsFactory

    def __init__(
        self,
        create_inverse_triples=True,
        literal_matrix_preprocessing="minmax",
        **kwargs
    ):
        super().__init__(
            training_path=FB15K237_TRAIN_PATH,
            testing_path=FB15K237_TEST_PATH,
            validation_path=FB15K237_VALIDATE_PATH,
            literals_path=FB15K237_LITERALS_PATH,
            create_inverse_triples=create_inverse_triples,
            literal_matrix_preprocessing=literal_matrix_preprocessing,
            min_occurrence=5,
            relation_regex="^(?!.*http://rdf\.freebase\.com/key/).*$",
            remove_duplicate_triples=False,
            **kwargs,
        )


if __name__ == "__main__":
    FB15K237SyntheticLiteralEvaluation().summarize()
