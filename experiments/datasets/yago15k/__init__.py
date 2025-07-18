# Copyright (c) 2025 Robert Bosch GmbH
# SPDX-License-Identifier: AGPL-3.0


__all__ = [
    "YAGO15K_TRAIN_PATH",
    "YAGO15K_TEST_PATH",
    "YAGO15K_VALIDATE_PATH",
    "YAGO15K_LITERALS_PATH",
    "YAGO15KLiteral",
]

import pathlib
from pykeen.datasets import NumericPathDataset
from pykeen.triples import TriplesNumericLiteralsFactory

HERE = pathlib.Path(__file__).resolve().parent

YAGO15K_TRAIN_PATH = HERE.joinpath("train.txt")
YAGO15K_TEST_PATH = HERE.joinpath("test.txt")
YAGO15K_VALIDATE_PATH = HERE.joinpath("valid.txt")
YAGO15K_NUMERIC_LITERALS_PATH = HERE.joinpath("numerical_literals.txt")

class YAGO15KLiteral(NumericPathDataset):
    training: TriplesNumericLiteralsFactory

    def __init__(self, create_inverse_triples=True, literal_matrix_preprocessing="minmax", **kwargs):
        super().__init__(
            training_path=YAGO15K_TRAIN_PATH,
            testing_path=YAGO15K_TEST_PATH,
            validation_path=YAGO15K_VALIDATE_PATH,
            literals_path=YAGO15K_NUMERIC_LITERALS_PATH,
            create_inverse_triples=create_inverse_triples,
            literal_matrix_preprocessing=literal_matrix_preprocessing,
            min_occurrence=5,
            remove_duplicate_triples=False,
            **kwargs,
        )

if __name__ == "__main__":
    YAGO15KLiteral().summarize()
