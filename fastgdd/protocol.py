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
DATASETS = ("cora", "citeseer", "flickr", "ogbn-arxiv", "reddit")
PILOT_DATASETS = ("reddit", "flickr", "ogbn-arxiv")
PILOT_SEEDS = (21, 22)
FORMAL_SEEDS = (15, 16, 17, 18, 19)

SETTINGS = {
    "cora": dict(
        inductive=False,
        nodes=35,
        classes=7,
        reduction_rate=0.25,
        prop_num=5,
        postprop_num=2,
        alpha=0.8,
        predropout=0.7,
        sp_ratio=0.06,
        preep=80,
        postep=2000,
        hidden=256,
        frcoe=0.01,
        predcoe=1.0,
        w1=0.1,
        w2=1.0,
        prewd=5e-4,
        prelr=0.01,
        prenlayers=2,
        csttemp=0.5,
        postlr_feat=1e-4,
        postwd_feat=5e-4,
        postlr_model=1e-2,
        postwd_model=5e-4,
        postlr_adj=1e-4,
        postwd_adj=5e-4,
        sp_type="attaw",
    ),
    "citeseer": dict(
        inductive=False,
        nodes=30,
        classes=6,
        reduction_rate=0.25,
        prop_num=2,
        postprop_num=1,
        alpha=0.8,
        predropout=0.7,
        sp_ratio=0.06,
        preep=120,
        postep=80,
        hidden=256,
        frcoe=0.01,
        predcoe=1.0,
        w1=0.1,
        w2=1.0,
        prewd=5e-4,
        prelr=0.01,
        prenlayers=2,
        csttemp=0.5,
        postlr_feat=1e-4,
        postwd_feat=5e-4,
        postlr_model=1e-2,
        postwd_model=5e-4,
        postlr_adj=1e-4,
        postwd_adj=5e-4,
        sp_type="attaw",
    ),
    "flickr": dict(
        inductive=True,
        nodes=44,
        classes=7,
        reduction_rate=0.001,
        prop_num=2,
        postprop_num=2,
        alpha=0.8,
        predropout=0.6,
        sp_ratio=0.5,
        preep=2000,
        postep=2000,
        hidden=256,
        frcoe=0.2,
        predcoe=0.8,
        w1=0.8,
        w2=1.0,
        prewd=5e-4,
        prelr=0.01,
        prenlayers=2,
        csttemp=0.5,
        postlr_feat=1e-4,
        postwd_feat=5e-4,
        postlr_model=1e-2,
        postwd_model=5e-4,
        postlr_adj=1e-4,
        postwd_adj=5e-4,
        sp_type="attaw",
    ),
    "ogbn-arxiv": dict(
        inductive=False,
        nodes=90,
        classes=40,
        reduction_rate=0.001,
        prop_num=20,
        postprop_num=10,
        alpha=0.92,
        predropout=0.6,
        sp_ratio=0.1,
        preep=1000,
        postep=1000,
        hidden=256,
        frcoe=1.4,
        predcoe=0.0125,
        w1=0.1,
        w2=1.0,
        prewd=5e-4,
        prelr=0.01,
        prenlayers=2,
        csttemp=0.5,
        postlr_feat=1e-4,
        postwd_feat=5e-4,
        postlr_model=1e-2,
        postwd_model=5e-4,
        postlr_adj=1e-4,
        postwd_adj=5e-4,
        sp_type="attaw",
    ),
    "reddit": dict(
        inductive=True,
        nodes=76,
        classes=41,
        reduction_rate=0.0005,
        prop_num=10,
        postprop_num=7,
        alpha=0.92,
        predropout=0.6,
        sp_ratio=0.1,
        preep=800,
        postep=600,
        hidden=512,
        frcoe=3.5,
        predcoe=0.038,
        w1=0.015,
        w2=1.0,
        prewd=5e-4,
        prelr=0.01,
        prenlayers=2,
        csttemp=0.5,
        postlr_feat=1e-4,
        postwd_feat=5e-4,
        postlr_model=1e-2,
        postwd_model=5e-4,
        postlr_adj=1e-4,
        postwd_adj=5e-4,
        sp_type="attaw",
    ),
}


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
def in_fastgdd_dir():
    prev = os.getcwd()
    os.chdir(HERE)
    try:
        yield
    finally:
        os.chdir(prev)


def load_dataset(dataset: str):
    """Load dataset using symlinks under fastgdd/."""
    with in_fastgdd_dir():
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
    tail = np.argsort(np.bincount(labels_train, minlength=nclass), kind="stable")[: nclass // 4]
    recalls = [correct[actual == label].mean() for label in tail if np.any(actual == label)]
    return dict(
        acc=float(correct.mean()),
        macro_f1=float(
            f1_score(actual, pred, labels=np.arange(nclass), average="macro", zero_division=0)
        ),
        tail_recall=float(np.mean(recalls)) if recalls else 0.0,
    )
