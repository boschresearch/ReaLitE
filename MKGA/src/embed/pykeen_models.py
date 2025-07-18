# This source code is from MKGA (w/ slight adaptations)
#   (https://gitlab.com/patryk.preisner/mkga/-/blob/main/src/embed/pykeen_models.py)
# Copyright (c) 2023 Patryk Preisner
# This source code is licensed under the Apache license found in the
# 3rd-party-licenses.txt file in the root directory of this source tree.

from pykeen import models
from pykeen.training import SLCWATrainingLoop
from pykeen.training.lcwa import LCWATrainingLoop, SymmetricLCWATrainingLoop
from pykeen.triples import TriplesFactory
from pykeen.triples.triples_factory import CoreTriplesFactory
from pykeen.triples.triples_numeric_literals_factory import (
    TriplesNumericLiteralsFactory,
)
from pykeen.utils import resolve_device
from pyrdf2vec.typings import Embeddings
from torch.optim import Adam
import pandas as pd
from typing import Tuple
import os
import torch
from utils import Data

FILEPATH = "data/preprocessed"


def _data_to_pykeen(data: Data) -> CoreTriplesFactory:
    """
    Convert data to PyKEEN TriplesFactory.

    Args:
        data: The input data to be converted.

    Returns:
        TriplesFactory: The converted PyKEEN TriplesFactory object.

    """
    if not os.path.exists(f"{FILEPATH}/{data.name}.tsv.gz"):
        print("pykeen file does not exist. Writing pykeen file...")
        print(data.name)
        df = pd.DataFrame(data.triples, columns=["h", "r", "t"])  # type: ignore
        df["h"] = df["h"].apply(lambda h: data.i2e[h][0])
        df["r"] = df["r"].apply(lambda r: data.i2r[r])
        df["t"] = df["t"].apply(lambda t: data.i2e[t][0])
        df.to_csv(
            f"{FILEPATH}/{data.name}.tsv.gz",
            index=False,
            sep="\t",
            compression="gzip",
        )

    if hasattr(data, "numeric_triples") and data.numeric_triples is not None:
        print("Converting numeric triples for PyKEEN")
        # write numeric triples to file
        if not os.path.exists(
            f"{FILEPATH}/{data.name}_numeric_triples.tsv.gz"
        ):
            print("pykeen file does not exist. Writing pykeen file...")
            print(f"{data.name}_numeric_triples")
            df = pd.DataFrame(data.numeric_triples, columns=["h", "r", "t"])  # type: ignore
            df["h"] = df["h"].apply(lambda h: data.i2e[h][0])
            df["r"] = df["r"].apply(lambda r: data.i2r[r])
            df["t"] = df["t"].apply(lambda t: data.i2e[t][0])

            df.to_csv(
                f"{FILEPATH}/{data.name}_numeric_triples.tsv.gz",
                index=False,
                sep="\t",
                compression="gzip",
                header=False,
            )

        return TriplesNumericLiteralsFactory.from_path(
            path=f"{FILEPATH}/{data.name}.tsv.gz",
            path_to_numeric_triples=f"{FILEPATH}/{data.name}_numeric_triples.tsv.gz",
        )

    return TriplesFactory.from_path(f"{FILEPATH}/{data.name}.tsv.gz")


class PykeenEmbedder:
    def __init__(
        self,
        embedder,
        data: Data,
        optimizer,
        train_loop_type,
        train_loop_args,
        optimizer_kwargs=None,
        model_kwargs=None,
    ):
        """
        PyKEEN Embedder Class.

        This class initializes a PyKEEN Embedder object, which encapsulates the embedding model,
        the provided data, optimizer, and other necessary components for training.

        Args:
            embedder: The PyKEEN embedding model.
            data (Data): The input data for embedder.
            optimizer: The optimizer used for training.
            train_loop_args: Additional arguments for the training loop.

        """
        self.data: Data = data
        torch.cuda.empty_cache()

        self.training_triples_factory = _data_to_pykeen(data)

        if model_kwargs:
            self.model = embedder(
                triples_factory=self.training_triples_factory,
                random_seed=42,
                **model_kwargs,
            )
        else:
            self.model = embedder(
                triples_factory=self.training_triples_factory, random_seed=42
            )  # let PyKEEN set default model kwargs

        self.model = self.model.to(resolve_device("gpu"))

        if optimizer_kwargs:
            optimizer = Adam(
                params=self.model.get_grad_params(), **optimizer_kwargs
            )
        else:
            optimizer = Adam(
                params=self.model.get_grad_params()
            )  # let PyKEEN set default optimizer kwargs

        if train_loop_type == "LCWA":
            training_loop_class = LCWATrainingLoop
        elif train_loop_type == "SLCWA":
            training_loop_class = SLCWATrainingLoop
        elif train_loop_type == "SymmetricLCWA":
            training_loop_class = SymmetricLCWATrainingLoop
        else:
            print(f"Unsupported training loop type: {train_loop_type}")
            exit(1)

        self.training_loop = training_loop_class(
            model=self.model,
            triples_factory=self.training_triples_factory,
            optimizer=optimizer,
        )
        self.train_loop_args = train_loop_args

    def fit_transform(self) -> Tuple[Embeddings, Embeddings, Embeddings]:
        """
        Fit the model and transform the data.

        This method fits a PyKEEN embedding model to the provided data and performs the transformation.

        Returns:
            Tuple[Embeddings, Embeddings, Embeddings]: A tuple containing base train and test embeddings
        """
        self.training_loop.train(
            triples_factory=self.training_triples_factory,
            **self.train_loop_args,
        )
        embeddings = (
            self.model.entity_representations[0]().detach().cpu().numpy()
        )

        if len(self.training_triples_factory.entity_to_id) < len(
            self.data.i2e
        ):
            pykeen_e2i = self.training_triples_factory.entity_to_id
            kga_train_e_labels = [
                self.data.i2e[e][0] for e in self.data.training[:, 0].tolist()
            ]
            kga_withheld_e_labels = [
                self.data.i2e[e][0] for e in self.data.withheld[:, 0].tolist()
            ]

            train_embeddings = [
                embeddings[pykeen_e2i[e]] for e in kga_train_e_labels
            ]
            test_embeddings = [
                embeddings[pykeen_e2i[e]] for e in kga_withheld_e_labels
            ]
        else:
            reorder = []
            for e in self.data.i2e:
                reorder.append(
                    self.training_triples_factory.entity_to_id[e[0]]
                )
            embeddings = embeddings[reorder]
            # train_entities, test_entities, train_target, test_taget = extract_ents(
            # self.data)  # extract necessary fields from data
            train_embeddings = embeddings[self.data.training[:, 0]]
            test_embeddings = embeddings[self.data.withheld[:, 0]]

        return embeddings, train_embeddings, test_embeddings


class TransE(PykeenEmbedder):
    def __init__(
        self,
        data: Data,
        optimizer="Adam",
        train_loop_type="LCWA",
        train_loop_args={"num_epochs": 5, "batch_size": 256},
    ):
        """
        TransE Embedder Class.

        This class initializes TransE, being a PyKEEN Embedder object

        Args:
            data (Data): The input data for embedder.
            optimizer: The optimizer used for training.
            train_loop_args: Additional arguments for the training loop.

        """
        super().__init__(
            models.TransE,
            data,
            optimizer,
            train_loop_type,
            train_loop_args,
        )


class ComplEx(PykeenEmbedder):
    def __init__(
        self,
        data: Data,
        optimizer="Adam",
        train_loop_type="LCWA",
        train_loop_args={"num_epochs": 5, "batch_size": 256},
    ):
        """
        ComplEx Embedder Class.

        This class initializes TransE, being a PyKEEN Embedder object

        Args:
            data (Data): The input data for embedder.
            optimizer: The optimizer used for training.
            train_loop_args: Additional arguments for the training loop.

        """
        super().__init__(
            models.ComplEx,
            data,
            optimizer,
            train_loop_type,
            train_loop_args,
        )


class SimplE(PykeenEmbedder):
    def __init__(
        self,
        data: Data,
        optimizer="Adam",
        train_loop_type="LCWA",
        train_loop_args={"num_epochs": 5, "batch_size": 256},
    ):
        """
        SimplE Embedder Class.

        This class initializes TransE, being a PyKEEN Embedder object

        Args:
            data (Data): The input data for embedder.
            optimizer: The optimizer used for training.
            train_loop_args: Additional arguments for the training loop.

        """
        super().__init__(
            models.SimplE,
            data,
            optimizer,
            train_loop_type,
            train_loop_args,
        )


class DistMult(PykeenEmbedder):
    def __init__(
        self,
        data: Data,
        optimizer="Adam",
        train_loop_type="LCWA",
        train_loop_args={"num_epochs": 5, "batch_size": 256},
    ):
        """
        DistMult Embedder Class.

        This class initializes TransE, being a PyKEEN Embedder object

        Args:
            data (Data): The input data for embedder.
            optimizer: The optimizer used for training.
            train_loop_args: Additional arguments for the training loop.

        """
        super().__init__(
            models.DistMult,
            data,
            optimizer,
            train_loop_type,
            train_loop_args,
        )


class TransEReaLitE(PykeenEmbedder):
    def __init__(
        self,
        data: Data,
        optimizer="Adam",
        train_loop_type="LCWA",
        train_loop_args={"num_epochs": 5, "batch_size": 256},
        optimizer_kwargs=None,
        model_kwargs=None,
    ):
        """
        TransE Embedder Class.

        This class initializes TransE, being a PyKEEN Embedder object

        Args:
            data (Data): The input data for embedder.
            optimizer: The optimizer used for training.
            train_loop_args: Additional arguments for the training loop.

        """
        super().__init__(
            models.multimodal.TransEReaLitE,
            data,
            optimizer,
            train_loop_type,
            train_loop_args,
            optimizer_kwargs,
            model_kwargs,
        )


class TransEReaLitEGated(PykeenEmbedder):
    def __init__(
        self,
        data: Data,
        optimizer="Adam",
        train_loop_type="LCWA",
        train_loop_args={"num_epochs": 5, "batch_size": 256},
        optimizer_kwargs=None,
        model_kwargs=None,
    ):
        """
        TransE Embedder Class.

        This class initializes TransE, being a PyKEEN Embedder object

        Args:
            data (Data): The input data for embedder.
            optimizer: The optimizer used for training.
            train_loop_args: Additional arguments for the training loop.

        """
        super().__init__(
            models.multimodal.TransEReaLitEGated,
            data,
            optimizer,
            train_loop_type,
            train_loop_args,
            optimizer_kwargs,
            model_kwargs,
        )


class DistMultReaLitE(PykeenEmbedder):
    def __init__(
        self,
        data: Data,
        optimizer="Adam",
        train_loop_type="LCWA",
        train_loop_args={"num_epochs": 5, "batch_size": 256},
        optimizer_kwargs=None,
        model_kwargs=None,
    ):
        """
        DistMult Embedder Class.

        This class initializes DistMult, being a PyKEEN Embedder object

        Args:
            data (Data): The input data for embedder.
            optimizer: The optimizer used for training.
            train_loop_args: Additional arguments for the training loop.

        """
        super().__init__(
            models.multimodal.DistMultReaLitE,
            data,
            optimizer,
            train_loop_type,
            train_loop_args,
            optimizer_kwargs,
            model_kwargs,
        )


class DistMultReaLitEGated(PykeenEmbedder):
    def __init__(
        self,
        data: Data,
        optimizer="Adam",
        train_loop_type="LCWA",
        train_loop_args={"num_epochs": 5, "batch_size": 256},
        optimizer_kwargs=None,
        model_kwargs=None,
    ):
        """
        DistMult Embedder Class.

        This class initializes DistMult, being a PyKEEN Embedder object

        Args:
            data (Data): The input data for embedder.
            optimizer: The optimizer used for training.
            train_loop_args: Additional arguments for the training loop.

        """
        super().__init__(
            models.multimodal.DistMultReaLitEGated,
            data,
            optimizer,
            train_loop_type,
            train_loop_args,
            optimizer_kwargs,
            model_kwargs,
        )
