# This source code is from MKGA (w/ slight adaptations)
#   (https://gitlab.com/patryk.preisner/mkga/-/blob/main/src/embed/__init__.py)
# Copyright (c) 2023 Patryk Preisner
# This source code is licensed under the Apache license found in the
# 3rd-party-licenses.txt file in the root directory of this source tree.

from .rdf_2_vec import RDF2Vec

from .pykeen_models import (
    TransE,
    ComplEx,
    DistMult,
    SimplE,
    DistMultReaLitE,
    DistMultReaLitEGated,
    TransEReaLitE,
    TransEReaLitEGated,
)
