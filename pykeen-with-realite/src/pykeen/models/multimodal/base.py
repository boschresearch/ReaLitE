# This source code is from PyKEEN (w/ slight adaptations)
#   (https://github.com/pykeen/pykeen/blob/4eb226196c2ec8edaa1775aef918e9cad91d897b/src/pykeen/models/multimodal/base.py)
# Copyright (c) 2019-2024 PyKEEN Project Team
# This source code is licensed under the MIT license found in the
# 3rd-party-licenses.txt file in the root directory of this source tree.

# -*- coding: utf-8 -*-

"""Base classes for multi-modal models."""

from typing import ClassVar, Tuple, Type

import torch
from class_resolver import (
    HintOrType,
    OneOrManyHintOrType,
    OneOrManyOptionalKwargs,
    OptionalKwargs,
)

from ..nbase import ERModel
from ...nn.combination import Combination
from ...nn.init import PretrainedInitializer
from ...nn.modules import Interaction
from ...nn.representation import (
    CombinedRepresentation,
    Embedding,
    Representation,
    TransformedRepresentation,
)
from ...triples import TriplesNumericLiteralsFactory
from ...utils import upgrade_to_sequence

__all__ = [
    "LiteralModel",
    "LiteralEntityAndRelationModel",
]


class LiteralModel(
    ERModel[
        Tuple[torch.FloatTensor, torch.FloatTensor],
        torch.FloatTensor,
        Tuple[torch.FloatTensor, torch.FloatTensor],
    ],
    autoreset=False,
):
    """Base class for models with entity literals that uses combinations from :class:`pykeen.nn.combinations`."""

    #: the interaction class (for generating the overview table)
    interaction_cls: ClassVar[Type[Interaction]]

    def __init__(
        self,
        triples_factory: TriplesNumericLiteralsFactory,
        interaction: HintOrType[Interaction[torch.FloatTensor, torch.FloatTensor, torch.FloatTensor]],
        entity_representations: OneOrManyHintOrType[Representation] = None,
        entity_representations_kwargs: OneOrManyOptionalKwargs = None,
        combination: HintOrType[Combination] = None,
        combination_kwargs: OptionalKwargs = None,
        **kwargs,
    ):
        """
        Initialize the model.

        :param triples_factory:
            the (training) triples factory
        :param interaction:
            the interaction function
        :param entity_representations:
            the entity representations (excluding the ones from literals)
        :param entity_representations_kwargs:
            the entity representations keyword-based parameters (excluding the ones from literals)
        :param combination:
            the combination for entity and literal representations
        :param combination_kwargs:
            keyword-based parameters for instantiating the combination
        :param kwargs:
            additional keyword-based parameters passed to :meth:`ERModel.__init__`
        """
        literals = triples_factory.get_numeric_literals_tensor()
        _max_id, *shape = literals.shape
        entity_representations = tuple(upgrade_to_sequence(entity_representations)) + (Embedding,)
        entity_representations_kwargs = tuple(upgrade_to_sequence(entity_representations_kwargs)) + (
            dict(
                shape=shape,
                initializer=PretrainedInitializer(tensor=literals),
                trainable=False,
            ),
        )
        super().__init__(
            triples_factory=triples_factory,
            interaction=interaction,
            entity_representations=CombinedRepresentation,
            entity_representations_kwargs=dict(
                # added by ERModel
                # max_id=triples_factory.num_entities,
                base=entity_representations,
                base_kwargs=entity_representations_kwargs,
                combination=combination,
                combination_kwargs=combination_kwargs,
            ),
            **kwargs,
        )


AGGR_METHODS = {
    "mean": lambda t: torch.mean(t, dim=0),
    "median": lambda t: torch.median(t, dim=0).values,
    "mode": lambda t: torch.mode(t, dim=0).values,
    "min": lambda t: torch.min(t, dim=0).values,
    "max": lambda t: torch.max(t, dim=0).values,
    "sum": lambda t: torch.sum(t, dim=0),
    "count": lambda t: torch.count_nonzero(t, dim=0),
    "variance": lambda t: torch.var(t, dim=0),
    "std": lambda t: torch.std(t, dim=0),
    "iqr": lambda t: torch.quantile(t, torch.tensor([0.75]), dim=0, keepdim=False)
    - torch.quantile(t, torch.tensor([0.25]), dim=0, keepdim=False),
    "range": lambda t: torch.max(t, dim=0).values - torch.min(t, dim=0).values,
}


def aggregate_and_combine(tensor):
    return torch.vstack([aggr(tensor) for aggr in AGGR_METHODS.values()])


def combine_literals_with_relation_repr(
    aggregation,
    literals,
    num_of_relations,
    mapped_triples,
    base_rel_repr,
    base_rel_repr_kwargs,
):
    relation_literals_h = [torch.zeros(literals.shape) for _ in range(num_of_relations)]
    relation_literals_t = [torch.zeros(literals.shape) for _ in range(num_of_relations)]

    for h, r, t in mapped_triples:
        relation_literals_h[r][h] = literals[h]
        relation_literals_t[r][t] = literals[t]

    if not aggregation:
        aggr_method = torch.flatten  # use all attributes
    elif aggregation != "all_learnable":
        aggr_method = AGGR_METHODS[aggregation]
        for r in range(num_of_relations):
            relation_literals_h[r] = aggr_method(relation_literals_h[r])
            relation_literals_t[r] = aggr_method(relation_literals_t[r])
    else:
        num_of_aggr_methods = len(AGGR_METHODS)
        aggr_per_attr_h = torch.empty((num_of_relations, literals.shape[1], num_of_aggr_methods))
        aggr_per_attr_t = torch.empty((num_of_relations, literals.shape[1], num_of_aggr_methods))
        for r in range(num_of_relations):
            aggr_per_attr_h[r] = torch.transpose(aggregate_and_combine(relation_literals_h[r]), 0, 1)
            aggr_per_attr_t[r] = torch.transpose(aggregate_and_combine(relation_literals_t[r]), 0, 1)

    if aggregation != "all_learnable":
        relation_literals_h = torch.vstack(relation_literals_h)
        relation_literals_t = torch.vstack(relation_literals_t)

        shape = relation_literals_h.shape[1:]  # common shape

        head_literal_repr = Embedding
        tail_literal_repr = Embedding
        head_literal_repr_kwargs = dict(
            shape=shape,
            initializer=PretrainedInitializer(tensor=relation_literals_h),
            trainable=False,
            # max_id=triples_factory.num_entities,
        )
        tail_literal_repr_kwargs = dict(
            shape=shape,
            initializer=PretrainedInitializer(tensor=relation_literals_t),
            trainable=False,
            # max_id=triples_factory.num_entities,
        )
    else:
        transformation = torch.nn.Sequential(
            torch.nn.Linear(in_features=num_of_aggr_methods, out_features=1),
            torch.nn.Sigmoid(),
        )

        shape = aggr_per_attr_h.shape[1:]  # common shape

        head_literal_repr = TransformedRepresentation
        tail_literal_repr = TransformedRepresentation
        head_literal_repr_kwargs = dict(
            transformation=transformation,
            base=Embedding,
            base_kwargs=dict(
                shape=shape,
                max_id=num_of_relations,
                initializer=PretrainedInitializer(tensor=aggr_per_attr_h),
                trainable=False,
            ),
        )
        tail_literal_repr_kwargs = dict(
            transformation=transformation,
            base=Embedding,
            base_kwargs=dict(
                shape=shape,
                max_id=num_of_relations,
                initializer=PretrainedInitializer(tensor=aggr_per_attr_t),
                trainable=False,
            ),
        )

    relation_representations = (head_literal_repr,) + tuple(upgrade_to_sequence(base_rel_repr)) + (tail_literal_repr,)
    relation_representations_kwargs = (
        (head_literal_repr_kwargs,) + tuple(upgrade_to_sequence(base_rel_repr_kwargs)) + (tail_literal_repr_kwargs,)
    )

    return relation_representations, relation_representations_kwargs


class LiteralEntityAndRelationModel(
    ERModel[
        Tuple[torch.FloatTensor, torch.FloatTensor],
        torch.FloatTensor,
        Tuple[torch.FloatTensor, torch.FloatTensor],
    ],
    autoreset=False,
):
    """Base class for models with entity and relation literals that uses combinations from :class:`pykeen.nn.combinations`."""

    #: the interaction class (for generating the overview table)
    interaction_cls: ClassVar[Type[Interaction]]

    def __init__(
        self,
        triples_factory: TriplesNumericLiteralsFactory,
        interaction: HintOrType[Interaction[torch.FloatTensor, torch.FloatTensor, torch.FloatTensor]],
        entity_representations: OneOrManyHintOrType[Representation] = None,
        entity_representations_kwargs: OneOrManyOptionalKwargs = None,
        relation_representations: OneOrManyHintOrType[Representation] = None,
        relation_representations_kwargs: OneOrManyOptionalKwargs = None,
        combination_entity: HintOrType[Combination] = None,
        combination_entity_kwargs: OptionalKwargs = None,
        combination_relation: HintOrType[Combination] = None,
        combination_relation_kwargs: OptionalKwargs = None,
        aggregation: str = None,
        **kwargs,
    ):
        """
        Initialize the model.

        :param triples_factory:
            the (training) triples factory
        :param interaction:
            the interaction function
        :param entity_representations:
            the entity representations (excluding the ones from literals)
        :param entity_representations_kwargs:
            the entity representations keyword-based parameters (excluding the ones from literals)
        :param relation_representations:
            the relation representations (excluding the ones from literals)
        :param relation_representations_kwargs:
            the relation representations keyword-based parameters (excluding the ones from literals)
        :param combination_entity:
            the combination for entity and literal representations
        :param combination_entity_kwargs:
            keyword-based parameters for instantiating the combination
        :param combination_relation:
            the combination for relation and literal representations
        :param combination_relation_kwargs:
            keyword-based parameters for instantiating the combination
        :param aggregation:
            aggregation method to apply per numeric attribute of head and tail entities for each relation
        :param kwargs:
            additional keyword-based parameters passed to :meth:`ERModel.__init__`
        """

        literals = triples_factory.get_numeric_literals_tensor()

        (
            relation_representations,
            relation_representations_kwargs,
        ) = combine_literals_with_relation_repr(
            aggregation,
            literals,
            triples_factory.num_relations,
            triples_factory.mapped_triples,
            relation_representations,
            relation_representations_kwargs,
        )

        if combination_entity:
            _max_id, *literals_shape = literals.shape

            entity_representations = tuple(upgrade_to_sequence(entity_representations)) + (Embedding,)
            entity_representations_kwargs = tuple(upgrade_to_sequence(entity_representations_kwargs)) + (
                dict(
                    shape=literals_shape,
                    initializer=PretrainedInitializer(tensor=literals),
                    trainable=False,
                ),
            )

            super().__init__(
                triples_factory=triples_factory,
                interaction=interaction,
                entity_representations=CombinedRepresentation,
                entity_representations_kwargs=dict(
                    # added by ERModel
                    # max_id=triples_factory.num_entities,
                    base=entity_representations,
                    base_kwargs=entity_representations_kwargs,
                    combination=combination_entity,
                    combination_kwargs=combination_entity_kwargs,
                ),
                relation_representations=CombinedRepresentation,
                relation_representations_kwargs=dict(
                    # added by ERModel
                    # max_id=triples_factory.num_entities,
                    base=relation_representations,
                    base_kwargs=relation_representations_kwargs,
                    combination=combination_relation,
                    combination_kwargs=combination_relation_kwargs,
                ),
                **kwargs,
            )
        else:
            super().__init__(
                triples_factory=triples_factory,
                interaction=interaction,
                entity_representations=entity_representations,
                entity_representations_kwargs=entity_representations_kwargs,
                relation_representations=CombinedRepresentation,
                relation_representations_kwargs=dict(
                    # added by ERModel
                    # max_id=triples_factory.num_entities,
                    base=relation_representations,
                    base_kwargs=relation_representations_kwargs,
                    combination=combination_relation,
                    combination_kwargs=combination_relation_kwargs,
                ),
                **kwargs,
            )
