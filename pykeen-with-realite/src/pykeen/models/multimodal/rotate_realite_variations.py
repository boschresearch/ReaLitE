# Copyright (c) 2025 Robert Bosch GmbH
# SPDX-License-Identifier: AGPL-3.0

# -*- coding: utf-8 -*-

"""Implementation of the RotatELiteral model."""

from typing import Any, ClassVar, Mapping, Type
from pykeen.nn.combination import ComplexSeparatedCombination, GatedCombination, GatedMultiCombination
from pykeen.nn.init import init_phases, xavier_uniform_
from pykeen.utils import complex_normalize
import torch

import torch.nn as nn

from .base import LiteralEntityAndRelationModel
from ...nn import ConcatProjectionCombination
from ...nn.modules import RotatEInteraction, Interaction
from ...triples import TriplesNumericLiteralsFactory

__all__ = [
    "RotatEReaLitEBase",
    "RotatEReaLitE",
    "RotatEReaLitEGated",
    "RotatEReaLitEWithLiteralEGated",
    "RotatEReaLitEGatedWithLiteralEGated",
]


class RotatEReaLitEBase(LiteralEntityAndRelationModel):
    #: The default strategy for optimizing the model's hyper-parameters
    hpo_default: ClassVar[Mapping[str, Any]] = dict(
        embedding_dim=dict(type=int, low=32, high=1024, q=16),
    )
    interaction_cls: ClassVar[Type[Interaction]] = RotatEInteraction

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
                    initializer=xavier_uniform_,
                    dtype=torch.cfloat,
                ),
            ],
            relation_representations_kwargs=[
                dict(
                    shape=embedding_dim,
                    initializer=init_phases,
                    constrainer=complex_normalize,
                    dtype=torch.cfloat,
                ),
            ],
            aggregation=aggregation,
            **kwargs,
        )


class RotatEReaLitE(RotatEReaLitEBase):
    #: The default strategy for optimizing the model's hyper-parameters
    hpo_default: ClassVar[Mapping[str, Any]] = dict(
        embedding_dim=dict(type=int, low=32, high=1024, q=16),
    )

    def __init__(
        self,
        triples_factory: TriplesNumericLiteralsFactory,
        embedding_dim: int = 200,
        input_dropout: float = 0.0,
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
                    activation=nn.Identity,
                    activation_kwargs=None,
                ),
            ),
            aggregation=aggregation,
            **kwargs,
        )


class RotatEReaLitEGated(RotatEReaLitEBase):
    #: The default strategy for optimizing the model's hyper-parameters
    hpo_default: ClassVar[Mapping[str, Any]] = dict(
        embedding_dim=dict(type=int, low=32, high=1024, q=16),
    )

    def __init__(
        self,
        triples_factory: TriplesNumericLiteralsFactory,
        embedding_dim: int = 200,
        input_dropout: float = 0.0,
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


class RotatEReaLitEWithLiteralEGated(RotatEReaLitEBase):
    #: The default strategy for optimizing the model's hyper-parameters
    hpo_default: ClassVar[Mapping[str, Any]] = dict(
        embedding_dim=dict(type=int, low=32, high=1024, q=16),
    )

    def __init__(
        self,
        triples_factory: TriplesNumericLiteralsFactory,
        embedding_dim: int = 200,
        input_dropout: float = 0.0,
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


class RotatEReaLitEGatedWithLiteralEGated(RotatEReaLitEBase):
    #: The default strategy for optimizing the model's hyper-parameters
    hpo_default: ClassVar[Mapping[str, Any]] = dict(
        embedding_dim=dict(type=int, low=32, high=1024, q=16),
    )

    def __init__(
        self,
        triples_factory: TriplesNumericLiteralsFactory,
        embedding_dim: int = 200,
        input_dropout: float = 0.0,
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
