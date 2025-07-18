# Copyright (c) 2025 Robert Bosch GmbH
# SPDX-License-Identifier: AGPL-3.0

# -*- coding: utf-8 -*-

"""Implementation of the ConvELiteral model."""

import logging
from typing import Any, ClassVar, Mapping, Optional, Type
from pykeen.nn.combination import GatedCombination, GatedMultiCombination
from pykeen.nn.init import xavier_normal_
import torch

import torch.nn as nn

from .base import LiteralEntityAndRelationModel
from ...constants import (
    DEFAULT_DROPOUT_HPO_RANGE,
)
from ...losses import BCEAfterSigmoidLoss, Loss
from ...nn import ConcatProjectionCombination
from ...nn.modules import ConvEInteraction, Interaction
from ...triples import TriplesNumericLiteralsFactory

__all__ = [
    "ConvEReaLitEBase",
    "ConvEReaLitE",
    "ConvEReaLitEGated",
    "ConvEReaLitEWithLiteralEGated",
    "ConvEReaLitEGatedWithLiteralEGated",
]
logger = logging.getLogger(__name__)


class ConvEReaLitEBase(LiteralEntityAndRelationModel):
    #: The default strategy for optimizing the model's hyper-parameters
    hpo_default: ClassVar[Mapping[str, Any]] = dict(
        output_channels=dict(type=int, low=4, high=6, scale="power_two"),
        input_dropout=DEFAULT_DROPOUT_HPO_RANGE,
        output_dropout=DEFAULT_DROPOUT_HPO_RANGE,
        feature_map_dropout=DEFAULT_DROPOUT_HPO_RANGE,
    )
    #: The default loss function class
    loss_default: ClassVar[Type[Loss]] = BCEAfterSigmoidLoss
    #: The default parameters for the default loss function class
    loss_default_kwargs: ClassVar[Mapping[str, Any]] = {}

    #: If batch normalization is enabled, this is: num_features – C from an expected input of size (N,C,L)
    bn0: Optional[torch.nn.BatchNorm2d]
    #: If batch normalization is enabled, this is: num_features – C from an expected input of size (N,C,H,W)
    bn1: Optional[torch.nn.BatchNorm2d]
    bn2: Optional[torch.nn.BatchNorm1d]

    interaction_cls: ClassVar[Type[Interaction]] = ConvEInteraction

    def __init__(
        self,
        triples_factory: TriplesNumericLiteralsFactory,
        input_channels: Optional[int] = None,
        output_channels: int = 32,
        embedding_height: Optional[int] = None,
        embedding_width: Optional[int] = None,
        kernel_height: int = 3,
        kernel_width: int = 3,
        input_dropout: float = 0.2,
        output_dropout: float = 0.3,
        feature_map_dropout: float = 0.2,
        embedding_dim: int = 50,
        apply_batch_normalization: bool = True,
        aggregation: str = None,
        **kwargs,
    ) -> None:
        """Initialize the model."""
        # ConvE should be trained with inverse triples
        if not triples_factory.create_inverse_triples:
            logger.warning(
                "\nThe ConvE model should be trained with inverse triples.\n"
                "This can be done by defining the TriplesFactory class with the _create_inverse_triples_ parameter set "
                "to true.",
            )

        super().__init__(
            triples_factory=triples_factory,
            interaction=self.interaction_cls,
            interaction_kwargs=dict(
                input_channels=input_channels,
                output_channels=output_channels,
                embedding_height=embedding_height,
                embedding_width=embedding_width,
                kernel_height=kernel_height,
                kernel_width=kernel_width,
                input_dropout=input_dropout,
                output_dropout=output_dropout,
                feature_map_dropout=feature_map_dropout,
                embedding_dim=embedding_dim,
                apply_batch_normalization=apply_batch_normalization,
            ),
            entity_representations_kwargs=[
                # entity embedding
                dict(
                    shape=embedding_dim,
                    initializer=xavier_normal_,
                ),
                # ConvE uses one bias for each entity
                dict(
                    shape=tuple(),
                    initializer=nn.init.zeros_,
                ),
            ],
            relation_representations_kwargs=[
                dict(
                    shape=embedding_dim,
                    initializer=xavier_normal_,
                ),
            ],
            aggregation=aggregation,
            **kwargs,
        )


class ConvEReaLitE(ConvEReaLitEBase):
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


class ConvEReaLitEGated(ConvEReaLitEBase):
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


class ConvEReaLitEWithLiteralEGated(ConvEReaLitEBase):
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


class ConvEReaLitEGatedWithLiteralEGated(ConvEReaLitEBase):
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
