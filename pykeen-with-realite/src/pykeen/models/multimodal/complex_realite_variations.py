# Copyright (c) 2025 Robert Bosch GmbH
# SPDX-License-Identifier: AGPL-3.0

# -*- coding: utf-8 -*-

from typing import Any, ClassVar, Mapping, Type
from pykeen.nn.combination import ComplexSeparatedCombination, GatedCombination, GatedMultiCombination
from torch.nn.init import normal_
from pykeen.regularizers import LpRegularizer
import torch
from ...losses import Loss, SoftplusLoss

import torch.nn as nn

from .base import LiteralEntityAndRelationModel
from ...constants import (
    DEFAULT_EMBEDDING_HPO_EMBEDDING_DIM_RANGE,
)
from ...nn import ConcatProjectionCombination
from ...nn.modules import ComplExInteraction, Interaction
from ...triples import TriplesNumericLiteralsFactory

__all__ = [
    "ComplExReaLitEBase",
    "ComplExReaLitE",
    "ComplExReaLitEGated",
    "ComplExReaLitEWithLiteralEGated",
    "ComplExReaLitEGatedWithLiteralEGated",
]


class ComplExReaLitEBase(LiteralEntityAndRelationModel):
    #: The default strategy for optimizing the model's hyper-parameters
    hpo_default: ClassVar[Mapping[str, Any]] = dict(
        embedding_dim=DEFAULT_EMBEDDING_HPO_EMBEDDING_DIM_RANGE,
    )
    #: The default loss function class
    loss_default: ClassVar[Type[Loss]] = SoftplusLoss
    #: The default parameters for the default loss function class
    loss_default_kwargs: ClassVar[Mapping[str, Any]] = dict(reduction="mean")
    #: The LP settings used by [trouillon2016]_ for ComplEx.
    regularizer_default_kwargs: ClassVar[Mapping[str, Any]] = dict(
        weight=0.01,
        p=2.0,
        normalize=True,
    )
    interaction_cls: ClassVar[Type[Interaction]] = ComplExInteraction

    def __init__(
        self,
        triples_factory: TriplesNumericLiteralsFactory,
        embedding_dim: int = 200,
        aggregation: str = None,
        **kwargs,
    ) -> None:
        super().__init__(
            triples_factory=triples_factory,
            interaction=self.interaction_cls,
            entity_representations_kwargs=[
                dict(
                    shape=embedding_dim,
                    initializer=normal_,
                    dtype=torch.cfloat,
                    regularizer=LpRegularizer,
                    regularizer_kwargs=ComplExReaLitEBase.regularizer_default_kwargs,
                ),
            ],
            relation_representations_kwargs=[
                dict(
                    shape=embedding_dim,
                    initializer=normal_,
                    dtype=torch.cfloat,
                    regularizer=LpRegularizer,
                    regularizer_kwargs=ComplExReaLitEBase.regularizer_default_kwargs,
                ),
            ],
            aggregation=aggregation,
            **kwargs,
        )


class ComplExReaLitE(ComplExReaLitEBase):
    def __init__(
        self,
        triples_factory: TriplesNumericLiteralsFactory,
        embedding_dim: int = 200,
        input_dropout: float = 0.2,
        aggregation: str = None,
        **kwargs,
    ) -> None:
        if not aggregation:
            literals_dim = triples_factory.literal_shape[0] * triples_factory.num_entities
        else:
            literals_dim = triples_factory.literal_shape[0]

        super().__init__(
            triples_factory=triples_factory,
            embedding_dim=embedding_dim,
            combination_relation=ComplexSeparatedCombination,
            combination_relation_kwargs=dict(
                combination=ConcatProjectionCombination,
                combination_kwargs=dict(
                    input_dims=[literals_dim, embedding_dim, literals_dim],
                    output_dim=embedding_dim,
                    bias=True,
                    dropout=input_dropout,
                    # no activation
                    activation=nn.Tanh,
                    activation_kwargs=None,
                ),
            ),
            aggregation=aggregation,
            **kwargs,
        )


class ComplExReaLitEGated(ComplExReaLitEBase):
    def __init__(
        self,
        triples_factory: TriplesNumericLiteralsFactory,
        embedding_dim: int = 200,
        input_dropout: float = 0.2,
        aggregation: str = None,
        **kwargs,
    ) -> None:
        if not aggregation:
            literals_dim = triples_factory.literal_shape[0] * triples_factory.num_entities
        else:
            literals_dim = triples_factory.literal_shape[0]

        super().__init__(
            embedding_dim=embedding_dim,
            triples_factory=triples_factory,
            combination_relation=ComplexSeparatedCombination,
            combination_relation_kwargs=dict(
                combination=GatedMultiCombination,
                combination_kwargs=dict(
                    input_dims=[literals_dim, embedding_dim, literals_dim],
                    embedding_pos=1,
                    output_dim=embedding_dim,
                    input_dropout=input_dropout,
                ),
            ),
            aggregation=aggregation,
            **kwargs,
        )


class ComplExReaLitEWithLiteralEGated(ComplExReaLitEBase):
    def __init__(
        self,
        triples_factory: TriplesNumericLiteralsFactory,
        embedding_dim: int = 200,
        input_dropout: float = 0.2,
        aggregation: str = None,
        **kwargs,
    ) -> None:
        if not aggregation:
            literals_dim = triples_factory.literal_shape[0] * triples_factory.num_entities
        else:
            literals_dim = triples_factory.literal_shape[0]

        super().__init__(
            embedding_dim=embedding_dim,
            triples_factory=triples_factory,
            combination_entity=ComplexSeparatedCombination,
            combination_entity_kwargs=dict(
                combination=GatedCombination,
                combination_kwargs=dict(
                    entity_dim=embedding_dim,
                    literal_dim=triples_factory.literal_shape[0],
                    input_dropout=input_dropout,
                ),
            ),
            combination_relation=ComplexSeparatedCombination,
            combination_relation_kwargs=dict(
                combination=ConcatProjectionCombination,
                combination_kwargs=dict(
                    input_dims=[literals_dim, embedding_dim, literals_dim],
                    output_dim=embedding_dim,
                    bias=True,
                    dropout=input_dropout,
                    # no activation
                    activation=nn.Identity,
                    activation_kwargs=None,
                ),
            ),
            aggregation=aggregation,
            **kwargs,
        )


class ComplExReaLitEGatedWithLiteralEGated(ComplExReaLitEBase):
    def __init__(
        self,
        triples_factory: TriplesNumericLiteralsFactory,
        embedding_dim: int = 200,
        input_dropout: float = 0.2,
        aggregation: str = None,
        **kwargs,
    ) -> None:
        if not aggregation:
            literals_dim = triples_factory.literal_shape[0] * triples_factory.num_entities
        else:
            literals_dim = triples_factory.literal_shape[0]

        super().__init__(
            embedding_dim=embedding_dim,
            triples_factory=triples_factory,
            combination_entity=ComplexSeparatedCombination,
            combination_entity_kwargs=dict(
                combination=GatedCombination,
                combination_kwargs=dict(
                    entity_dim=embedding_dim,
                    literal_dim=triples_factory.literal_shape[0],
                    input_dropout=input_dropout,
                ),
            ),
            combination_relation=ComplexSeparatedCombination,
            combination_relation_kwargs=dict(
                combination=GatedMultiCombination,
                combination_kwargs=dict(
                    input_dims=[literals_dim, embedding_dim, literals_dim],
                    embedding_pos=1,
                    output_dim=embedding_dim,
                    input_dropout=input_dropout,
                ),
            ),
            aggregation=aggregation,
            **kwargs,
        )
