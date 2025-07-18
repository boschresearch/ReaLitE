# -*- coding: utf-8 -*-

"""Multimodal KGE Models.

.. [kristiadi2018] Kristiadi, A.., *et al.* (2018) `Incorporating literals into knowledge graph embeddings.
   <https://arxiv.org/abs/1802.00934>`_. *arXiv*, 1802.00934.
"""

from .base import LiteralModel
from .complex_literal import ComplExLiteral
from .distmult_literal import DistMultLiteral
from .distmult_literal_gated import DistMultLiteralGated

from .transe_realite_variations import *
from .distmult_realite_variations import *
from .complex_realite_variations import *
from .conve_realite_variations import *
from .rotate_realite_variations import *
from .tucker_realite_variations import *

__all__ = [
    "LiteralModel",
    "ComplExLiteral",
    "DistMultLiteral",
    "DistMultReaLitE",
    "DistMultLiteralGated",
    "DistMultReaLitEGated",
    "DistMultReaLitEWithLiteralEGated",
    "DistMultReaLitEGatedWithLiteralEGated",
    "TransEReaLitE",
    "TransEReaLitEGated",
    "TransEReaLitEWithLiteralEGated",
    "TransEReaLitEGatedWithLiteralEGated",
    "ComplExReaLitE",
    "ComplExReaLitEGated",
    "ComplExReaLitEWithLiteralEGated",
    "ComplExReaLitEGatedWithLiteralEGated",
    "ConvEReaLitE",
    "ConvEReaLitEGated",
    "ConvEReaLitEWithLiteralEGated",
    "ConvEReaLitEGatedWithLiteralEGated",
    "RotatEReaLitE",
    "RotatEReaLitEGated",
    "RotatEReaLitEWithLiteralEGated",
    "RotatEReaLitEGatedWithLiteralEGated",
    "TuckERReaLitE",
    "TuckERReaLitEGated",
    "TuckERReaLitEWithLiteralEGated",
    "TuckERReaLitEGatedWithLiteralEGated",
]
