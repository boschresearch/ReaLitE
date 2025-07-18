# Copyright (c) 2025 Robert Bosch GmbH
# SPDX-License-Identifier: AGPL-3.0

# -*- coding: utf-8 -*-

"""Implementation of the TuckerLiteral model."""

from typing import Any, ClassVar, Mapping, Optional, Type
from pykeen.nn.combination import GatedCombination, GatedMultiCombination
from pykeen.nn.init import xavier_normal_

import torch.nn as nn

from .base import LiteralEntityAndRelationModel
from ...constants import (
    DEFAULT_DROPOUT_HPO_RANGE,
    DEFAULT_EMBEDDING_HPO_EMBEDDING_DIM_RANGE,
)
from ...losses import BCEAfterSigmoidLoss, Loss
from ...nn import ConcatProjectionCombination
from ...nn.modules import TuckerInteraction, Interaction
from ...triples import TriplesNumericLiteralsFactory

__all__ = [
    "TuckERReaLitEBase",
    "TuckERReaLitE",
    "TuckERReaLitEGated",
    "TuckERReaLitEWithLiteralEGated",
    "TuckERReaLitEGatedWithLiteralEGated",
]


class TuckERReaLitEBase(LiteralEntityAndRelationModel):
    #: The default strategy for optimizing the model's hyper-parameters
    hpo_default: ClassVar[Mapping[str, Any]] = dict(
        embedding_dim=DEFAULT_EMBEDDING_HPO_EMBEDDING_DIM_RANGE,
        relation_dim=DEFAULT_EMBEDDING_HPO_EMBEDDING_DIM_RANGE,
        dropout_0=DEFAULT_DROPOUT_HPO_RANGE,
        dropout_1=DEFAULT_DROPOUT_HPO_RANGE,
        dropout_2=DEFAULT_DROPOUT_HPO_RANGE,
    )
    #: The default loss function class
    loss_default: ClassVar[Type[Loss]] = BCEAfterSigmoidLoss
    #: The default parameters for the default loss function class
    loss_default_kwargs: ClassVar[Mapping[str, Any]] = {}
    interaction_cls: ClassVar[Type[Interaction]] = TuckerInteraction

    def __init__(
        self,
        triples_factory: TriplesNumericLiteralsFactory,
        embedding_dim: int = 200,
        relation_dim: Optional[int] = None,
        dropout_0: float = 0.3,
        dropout_1: float = 0.4,
        dropout_2: float = 0.5,
        apply_batch_normalization: bool = True,
        aggregation: str = None,
        **kwargs,
    ) -> None:
        relation_dim = relation_dim or embedding_dim
        super().__init__(
            triples_factory=triples_factory,
            interaction=self.interaction_cls,
            interaction_kwargs=dict(
                embedding_dim=embedding_dim,
                relation_dim=relation_dim,
                head_dropout=dropout_0,  # TODO: rename
                relation_dropout=dropout_1,
                head_relation_dropout=dropout_2,
                apply_batch_normalization=apply_batch_normalization,
                core_initializer=None,
                core_initializer_kwargs=None,
            ),
            entity_representations_kwargs=[
                dict(
                    shape=embedding_dim,
                    initializer=xavier_normal_,
                ),
            ],
            relation_representations_kwargs=[
                dict(
                    shape=relation_dim,
                    initializer=xavier_normal_,
                ),
            ],
            aggregation=aggregation,
            **kwargs,
        )


class TuckERReaLitE(TuckERReaLitEBase):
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


class TuckERReaLitEGated(TuckERReaLitEBase):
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


class TuckERReaLitEWithLiteralEGated(TuckERReaLitEBase):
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


class TuckERReaLitEGatedWithLiteralEGated(TuckERReaLitEBase):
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
