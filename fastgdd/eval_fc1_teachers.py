"""Reproducible 5-dataset FC1 teacher accuracy and tail-recall evaluation (Base vs. Fast FC1).

Usage:
    python fastgdd/eval_fc1_teachers.py --out fastgdd/fc1_five_datasets_eval.json
"""

import argparse
from contextlib import redirect_stdout
import io
import json
from pathlib import Path

import numpy as np
import torch

from fast_teacher import propagate_features, train_baseline_teacher, train_fast_teacher
from protocol import (
    DATASETS,
    DEVICE,
    FORMAL_SEEDS,
    HERE,
    SETTINGS,
    eval_predictions,
    load_dataset,
    seed_everything,
    utils,
)
from runner import _prepare_graph_tensors


def evaluate_fc1_teachers(datasets=DATASETS, seeds=FORMAL_SEEDS, device: str = DEVICE) -> dict:
    locked = json.loads((HERE / "locked.json").read_text(encoding="utf-8"))
    ridge_cfg = locked["ridge"]
    out = {
        "device": device,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "seeds": list(seeds),
        "ridge_config": ridge_cfg,
        "datasets": {},
    }

    for ds in datasets:
        cfg = {**SETTINGS[ds], "dataset": ds}
        with redirect_stdout(io.StringIO()):
            data = load_dataset(ds)

        base_accs, fast_accs = [], []
        base_tails, fast_tails = [], []
        per_seed = []

        for seed in seeds:
            seed_everything(seed)
            prep = _prepare_graph_tensors(data, cfg, ds)
            if cfg["inductive"]:
                feat_te = torch.as_tensor(data.feat_test, dtype=torch.float32, device=device)
                adj_te = utils.sparse_mx_to_torch_sparse_tensor(data.adj_test).to(device)
                adj_te_norm = utils.normalize_adj_tensor(adj_te, sparse=True)
                target_te = propagate_features(feat_te, adj_te_norm, cfg["prop_num"], cfg["alpha"])
            else:
                idx_te = torch.as_tensor(data.idx_test, dtype=torch.long, device=device)
                target_te = prep["target_all"][idx_te]

            seed_everything(seed)
            with redirect_stdout(io.StringIO()):
                bt, _ = train_baseline_teacher(
                    cfg,
                    prep["target_train"],
                    prep["labels_train"],
                    prep["target_val"],
                    prep["labels_val"],
                    prep["target_all"],
                    prep["adj_norm"],
                    prep["idx_train"],
                    data,
                    cfg["preep"],
                    device=device,
                )
            with torch.no_grad():
                _, te_logits = bt.predict(target_te, mode="e")
                b_pred = te_logits.argmax(1).cpu().numpy()
            bm = eval_predictions(data.labels_test, b_pred, int(data.nclass), data.labels_train)

            seed_everything(seed)
            with redirect_stdout(io.StringIO()):
                ft, _ = train_fast_teacher(
                    cfg,
                    prep["target_train"],
                    prep["labels_train"],
                    prep["target_val"],
                    prep["labels_val"],
                    prep["target_all"],
                    cfg["classes"],
                    lam=ridge_cfg["lam"],
                    fast_steps=ridge_cfg["fast_steps"],
                    lr=ridge_cfg["lr"],
                    device=device,
                )
            with torch.no_grad():
                _, f_logits = ft(target_te, mode="e")
                f_pred = f_logits.argmax(1).cpu().numpy()
            fm = eval_predictions(data.labels_test, f_pred, int(data.nclass), data.labels_train)

            base_accs.append(bm["acc"] * 100.0)
            fast_accs.append(fm["acc"] * 100.0)
            base_tails.append(bm["tail_recall"] * 100.0)
            fast_tails.append(fm["tail_recall"] * 100.0)
            per_seed.append(
                dict(
                    seed=seed,
                    base_acc_pct=bm["acc"] * 100.0,
                    base_tail_pct=bm["tail_recall"] * 100.0,
                    fast_acc_pct=fm["acc"] * 100.0,
                    fast_tail_pct=fm["tail_recall"] * 100.0,
                )
            )

        out["datasets"][ds] = dict(
            base_fc1_acc_mean_pct=round(float(np.mean(base_accs)), 2),
            base_fc1_acc_std_pct=round(float(np.std(base_accs)), 2),
            base_fc1_tail_pct=round(float(np.mean(base_tails)), 2),
            fast_fc1_acc_mean_pct=round(float(np.mean(fast_accs)), 2),
            fast_fc1_acc_std_pct=round(float(np.std(fast_accs)), 2),
            fast_fc1_tail_pct=round(float(np.mean(fast_tails)), 2),
            per_seed=per_seed,
        )
        print(
            f"{ds:11s} | BaseFC1: {np.mean(base_accs):6.2f}±{np.std(base_accs):.2f} "
            f"(tail {np.mean(base_tails):5.2f}) | FastFC1: {np.mean(fast_accs):6.2f}±{np.std(fast_accs):.2f} "
            f"(tail {np.mean(fast_tails):5.2f})",
            flush=True,
        )
    return out


def main():
    parser = argparse.ArgumentParser(description="Evaluate Base vs. Fast FC1 teacher accuracy across 5 datasets.")
    parser.add_argument("--out", type=Path, default=HERE / "fc1_five_datasets_eval.json")
    args = parser.parse_args()
    res = evaluate_fc1_teachers()
    args.out.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"WROTE {args.out}")


if __name__ == "__main__":
    main()
