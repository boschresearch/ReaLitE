# Copyright (c) 2025 Robert Bosch GmbH
# SPDX-License-Identifier: AGPL-3.0

import argparse
import os
import sys
import numpy as np

HERE = os.path.dirname(os.path.realpath(__file__))
KGA_DIR = os.path.join(HERE, "..", "..", "KGA")
KGA_TUCKER_DIR = os.path.join(KGA_DIR, "tucker")

sys.path.append(KGA_TUCKER_DIR)

os.chdir(KGA_DIR)

import torch
from load_data import Data
import logging
from collections import defaultdict
import argparse
import os
import json
from model import *
from main import Experiment


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataset",
        type=str,
        default="fb15k237",
        nargs="?",
        help="Which dataset to use?",
    )
    parser.add_argument(
        "--model_output",
        type=str,
        default="tucker",
        nargs="?",
        help="dirname of the model's output files",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="tucker",
        nargs="?",
        help="model to test",
    )
    parser.add_argument("--input", type=str, default="data", help="input path")
    parser.add_argument("--output", type=str, default="out", help="output path")
    args = parser.parse_args()

    data_dir = f"{args.input}/%s/" % args.dataset
    torch.backends.cudnn.deterministic = True
    seed = 20
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available:
        torch.cuda.manual_seed_all(seed)

    device = "cuda" if torch.cuda.is_available() else "cpu"

    d = Data(data_dir=data_dir, reverse=True)

    save_best = False
    dataset = args.dataset
    log_file = f"{args.output}/{dataset}_{args.model_output}_test.log"
    experiment = Experiment(cuda=True)

    if "distmult_literal" in args.model:
        model = DistMult_Literal(
            d,
            200,
            200,
            **{
                "input_dropout": 0.2,
                "ent2idx": {d.entities[i]: i for i in range(len(d.entities))},
                "dataset": dataset,
            },
        )
    elif "distmult" in args.model:
        model = DistMult(
            d,
            200,
            200,
            **{
                "input_dropout": 0.2,
            },
        )
    elif "complex_literal" in args.model:
        model = ComplEx_Literal(
            d,
            400,
            400,
            **{
                "input_dropout": 0.2,
                "ent2idx": {d.entities[i]: i for i in range(len(d.entities))},
                "dataset": dataset,
            },
        )
    elif "complex" in args.model:
        model = ComplEx(
            d,
            400,
            400,
            **{
                "input_dropout": 0.2,
            },
        )
    elif "conve" in args.model:
        model = ConvE(
            d,
            200,
            200,
            **{
                "input_dropout": 0.2,
                "hidden_dropout1": 0.3,
                "feature_map_dropout": 0.2,
                "use_bias": True,
                "hidden_size": 9728,
                "embedding_shape1": 20,
            },
        )
    elif "tucker_literal" in args.model:
        if "fb15k237" in args.dataset:
            model = TuckER_Literal(
                d,
                200,
                200,
                **{
                    "input_dropout": 0.2,
                    "hidden_dropout1": 0.4,
                    "hidden_dropout2": 0.5,
                    "device": device,
                    "ent2idx": {d.entities[i]: i for i in range(len(d.entities))},
                    "dataset": dataset,
                },
            )
        else:
            model = TuckER_Literal(
                d,
                200,
                200,
                **{
                    "input_dropout": 0.2,
                    "hidden_dropout1": 0.2,
                    "hidden_dropout2": 0.3,
                    "device": device,
                    "ent2idx": {d.entities[i]: i for i in range(len(d.entities))},
                    "dataset": dataset,
                },
            )
    elif "tucker" in args.model:
        if "fb15k237" in args.dataset:
            model = TuckER(
                d,
                200,
                200,
                **{
                    "input_dropout": 0.2,
                    "hidden_dropout1": 0.4,
                    "hidden_dropout2": 0.5,
                    "device": device,
                },
            )
        else:
            model = TuckER(
                d,
                200,
                200,
                **{
                    "input_dropout": 0.2,
                    "hidden_dropout1": 0.2,
                    "hidden_dropout2": 0.3,
                    "device": device,
                },
            )
    else:
        print("Unsupported Model", args.model)
        exit()

    if torch.cuda.is_available():
        model.load_state_dict(
            torch.load(f"{args.output}/{args.model_output}/{args.model}.model")
        )
        model = model.cuda()
        if "_literal" in args.model:
            model.numerical_literals = model.numerical_literals.cuda()
    else:
        model.load_state_dict(
            torch.load(
                f"{args.output}/{args.model_output}/{args.model}.model",
                map_location="cpu",
            )
        )

    model.eval()
    experiment.evaluate(model, d.test_data)
