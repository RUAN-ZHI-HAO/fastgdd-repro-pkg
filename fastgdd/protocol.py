"""Shared dataset specs, loading, timing, and evaluation metrics for FastClustGDD."""

from contextlib import contextmanager
import os
from pathlib import Path
import random
import sys
import time

import numpy as np
from sklearn.metrics import f1_score
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
UPSTREAM = ROOT / "upstream"

for p in (str(HERE), str(UPSTREAM)):
    if p not in sys.path:
        sys.path.insert(0, p)

import deep_robust_utils as utils  # noqa: E402
from utils import Transd2Ind, get_dataset  # noqa: E402
from utils_graphsaint import DataGraphSAINT  # noqa: E402

DEVICE = "cuda:0"
from experiment_config import DATASETS, PILOT_DATASETS, PILOT_SEEDS, FORMAL_SEEDS, SETTINGS


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)


def elapsed(fn, *args, **kwargs):
    torch.cuda.synchronize()
    start = time.perf_counter()
    result = fn(*args, **kwargs)
    torch.cuda.synchronize()
    return result, time.perf_counter() - start


@contextmanager
def in_data_dir():
    prev = os.getcwd()
    os.chdir(ROOT / "data")
    try:
        yield
    finally:
        os.chdir(prev)


def load_dataset(dataset: str):
    """Load dataset relative to the package data directory."""
    with in_data_dir():
        if dataset in ("flickr", "reddit", "ogbn-arxiv"):
            return DataGraphSAINT(dataset)
        data_full = get_dataset(dataset, normalize_features=True)
        return Transd2Ind(data_full, keep_ratio=1.0)


def validate_now(step: int, total: int) -> bool:
    return step == 1 or step % 5 == 0 or step == total


def schedule(total: int) -> list[int]:
    return [step for step in range(1, total + 1) if validate_now(step, total)]


def eval_predictions(actual, pred, nclass: int, labels_train) -> dict[str, float]:
    actual = np.asarray(actual)
    pred = np.asarray(pred)
    correct = pred == actual
    # Equal counts retain ascending label ID. On balanced Planetoid splits this selects class 0.
    tail = np.argsort(np.bincount(labels_train, minlength=nclass), kind="stable")[: nclass // 4]
    recalls = [correct[actual == label].mean() for label in tail if np.any(actual == label)]
    return dict(
        acc=float(correct.mean()),
        macro_f1=float(
            f1_score(actual, pred, labels=np.arange(nclass), average="macro", zero_division=0)
        ),
        tail_recall=float(np.mean(recalls)) if recalls else 0.0,
    )
