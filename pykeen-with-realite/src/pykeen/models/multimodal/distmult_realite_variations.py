# Copyright (c) 2025 Robert Bosch GmbH
# SPDX-License-Identifier: AGPL-3.0

# -*- coding: utf-8 -*-

"""Implementation of the DistMultLiteral model."""

from typing import Any, ClassVar, Mapping, Type
from pykeen.nn.combination import GatedCombination, GatedMultiCombination

import torch.nn as nn

from .base import LiteralEntityAndRelationModel
from ...constants import (
    DEFAULT_DROPOUT_HPO_RANGE,
    DEFAULT_EMBEDDING_HPO_EMBEDDING_DIM_RANGE,
)
from ...nn import ConcatProjectionCombination
from ...nn.modules import DistMultInteraction, Interaction
from ...triples import TriplesNumericLiteralsFactory

__all__ = [
    "DistMultReaLitEBase",
    "DistMultReaLitE",
    "DistMultReaLitEGated",
    "DistMultReaLitEWithLiteralEGated",
    "DistMultReaLitEGatedWithLiteralEGated",
]


class DistMultReaLitEBase(LiteralEntityAndRelationModel):
    #: The default strategy for optimizing the model's hyper-parameters
    hpo_default: ClassVar[Mapping[str, Any]] = dict(
        embedding_dim=DEFAULT_EMBEDDING_HPO_EMBEDDING_DIM_RANGE,
        input_dropout=DEFAULT_DROPOUT_HPO_RANGE,
    )
    #: The default parameters for the default loss function class
    loss_default_kwargs: ClassVar[Mapping[str, Any]] = dict(margin=0.0)
    interaction_cls: ClassVar[Type[Interaction]] = DistMultInteraction

    def __init__(
        self,
        triples_factory: TriplesNumericLiteralsFactory,
        embedding_dim: int = 50,
        aggregation: str = None,
        **kwargs,
    ) -> None:
        super().__init__(
            triples_factory=triples_factory,
            interaction=self.interaction_cls,
            entity_representations_kwargs=[
                dict(
                    shape=embedding_dim,
                    initializer=nn.init.xavier_normal_,
                ),
            ],
            relation_representations_kwargs=[
                dict(
                    shape=embedding_dim,
                    initializer=nn.init.xavier_normal_,
                ),
            ],
            aggregation=aggregation,
            **kwargs,
        )


class DistMultReaLitE(DistMultReaLitEBase):
    #: The default strategy for optimizing the model's hyper-parameters
    hpo_default: ClassVar[Mapping[str, Any]] = dict(
        embedding_dim=DEFAULT_EMBEDDING_HPO_EMBEDDING_DIM_RANGE,
        input_dropout=DEFAULT_DROPOUT_HPO_RANGE,
    )
    #: The default parameters for the default loss function class
    loss_default_kwargs: ClassVar[Mapping[str, Any]] = dict(margin=0.0)

    def __init__(
        self,
        triples_factory: TriplesNumericLiteralsFactory,
        embedding_dim: int = 50,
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
            combination_relation=ConcatProjectionCombination,
            combination_relation_kwargs=dict(
                input_dims=[literals_dim, embedding_dim, literals_dim],
                output_dim=embedding_dim,
                bias=True,
                dropout=input_dropout,
                # no activation
                activation=nn.Identity,
                activation_kwargs=None,
            ),
            aggregation=aggregation,
            **kwargs,
        )


class DistMultReaLitEGated(DistMultReaLitEBase):
    #: The default strategy for optimizing the model's hyper-parameters
    hpo_default: ClassVar[Mapping[str, Any]] = dict(
        embedding_dim=DEFAULT_EMBEDDING_HPO_EMBEDDING_DIM_RANGE,
        input_dropout=DEFAULT_DROPOUT_HPO_RANGE,
    )
    #: The default parameters for the default loss function class
    loss_default_kwargs: ClassVar[Mapping[str, Any]] = dict(margin=0.0)

    def __init__(
        self,
        triples_factory: TriplesNumericLiteralsFactory,
        embedding_dim: int = 50,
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
            combination_relation=GatedMultiCombination,
            combination_relation_kwargs=dict(
                input_dims=[literals_dim, embedding_dim, literals_dim],
                embedding_pos=1,
                output_dim=embedding_dim,
                input_dropout=input_dropout,
            ),
            aggregation=aggregation,
            **kwargs,
        )


class DistMultReaLitEWithLiteralEGated(DistMultReaLitEBase):
    #: The default strategy for optimizing the model's hyper-parameters
    hpo_default: ClassVar[Mapping[str, Any]] = dict(
        embedding_dim=DEFAULT_EMBEDDING_HPO_EMBEDDING_DIM_RANGE,
        input_dropout=DEFAULT_DROPOUT_HPO_RANGE,
    )
    #: The default parameters for the default loss function class
    loss_default_kwargs: ClassVar[Mapping[str, Any]] = dict(margin=0.0)

    def __init__(
        self,
        triples_factory: TriplesNumericLiteralsFactory,
        embedding_dim: int = 50,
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
            combination_entity=GatedCombination,
            combination_entity_kwargs=dict(
                entity_dim=embedding_dim,
                literal_dim=triples_factory.literal_shape[0],
                input_dropout=input_dropout,
            ),
            combination_relation=ConcatProjectionCombination,
            combination_relation_kwargs=dict(
                input_dims=[literals_dim, embedding_dim, literals_dim],
                output_dim=embedding_dim,
                bias=True,
                dropout=input_dropout,
                # no activation
                activation=nn.Identity,
                activation_kwargs=None,
            ),
            aggregation=aggregation,
            **kwargs,
        )


class DistMultReaLitEGatedWithLiteralEGated(DistMultReaLitEBase):
    #: The default strategy for optimizing the model's hyper-parameters
    hpo_default: ClassVar[Mapping[str, Any]] = dict(
        embedding_dim=DEFAULT_EMBEDDING_HPO_EMBEDDING_DIM_RANGE,
        input_dropout=DEFAULT_DROPOUT_HPO_RANGE,
    )
    #: The default parameters for the default loss function class
    loss_default_kwargs: ClassVar[Mapping[str, Any]] = dict(margin=0.0)

    def __init__(
        self,
        triples_factory: TriplesNumericLiteralsFactory,
        embedding_dim: int = 50,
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
            combination_entity=GatedCombination,
            combination_entity_kwargs=dict(
                entity_dim=embedding_dim,
                literal_dim=triples_factory.literal_shape[0],
                input_dropout=input_dropout,
            ),
            combination_relation=GatedMultiCombination,
            combination_relation_kwargs=dict(
                input_dims=[literals_dim, embedding_dim, literals_dim],
                embedding_pos=1,
                output_dim=embedding_dim,
                input_dropout=input_dropout,
            ),
            aggregation=aggregation,
            **kwargs,
        )
