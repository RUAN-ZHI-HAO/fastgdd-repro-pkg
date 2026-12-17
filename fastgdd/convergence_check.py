"""Fair convergence comparison: CAAR-B vs FastClustGDD at 300 & 600 epochs + val trajectories."""

import argparse
from provenance import identity, save_json
from copy import deepcopy
import json
from math import sqrt
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats
import torch
import torch.nn.functional as F

from protocol import (
    DATASETS,
    DEVICE,
    FORMAL_SEEDS,
    HERE,
    SETTINGS,
    elapsed,
    load_dataset,
    schedule,
    seed_everything,
    validate_now,
)
from clustering import coarsen_adjacency
from downstream import downstream_model, enable_identity_bypass
from fast_teacher import train_baseline_teacher, train_fast_teacher
from refiner import (
    compute_cluster_posteriors,
    refine_pa_ftr,
    run_baseline_caar_b,
    single_view_polynomial,
)
from runner import (
    _cluster_from_logits,
    _evaluate_downstream,
    _prepare_graph_tensors,
    _upstream_multiview,
    _val_and_test_graphs,
)


def fit_with_trace(data, cfg: dict, feat_syn: torch.Tensor, labels_syn: torch.Tensor,
                   val_graph: tuple, val_y: torch.Tensor, val_idx,
                   seed: int, iters: int):
    """Train downstream GCN (Identity Shortcut) and record validation trace."""
    enable_identity_bypass()
    seed_everything(seed)
    model = downstream_model(data, cfg, DEVICE)
    model.initialize()
    model.multi_label = False
    optimizer = torch.optim.Adam(model.parameters(), lr=model.lr, weight_decay=model.weight_decay)

    best = -1.0
    state = deepcopy(model.state_dict())
    trace = []
    feat_detached = feat_syn.detach()

    torch.cuda.synchronize()
    start = time.perf_counter()

    for epoch in range(iters):
        if epoch == iters // 2:
            optimizer = torch.optim.Adam(
                model.parameters(), lr=model.lr * 0.1, weight_decay=model.weight_decay
            )
        model.train()
        optimizer.zero_grad()
        loss = F.nll_loss(model(feat_detached, None), labels_syn)
        loss.backward()
        optimizer.step()

        model.eval()
        if validate_now(epoch + 1, iters):
            with torch.no_grad():
                pred = model(*val_graph)
                pred = pred if val_idx is None else pred[val_idx]
                acc = float((pred.argmax(1) == val_y).double().mean().item())
                if acc > best:
                    best = acc
                    state = deepcopy(model.state_dict())
            torch.cuda.synchronize()
            trace.append((epoch + 1, acc, time.perf_counter() - start))

    torch.cuda.synchronize()
    fit_s = time.perf_counter() - start
    cpu_state = {k: v.cpu() for k, v in state.items()}
    return cpu_state, dict(val_best=best, fit_s=fit_s, trace=trace)


def mean_ci(values: list[float]) -> tuple[float, float, float]:
    arr = np.asarray(values, dtype=np.float64)
    m = float(arr.mean())
    if len(arr) < 2:
        return m, m, m
    sd = float(arr.std(ddof=1))
    if sd == 0.0:
        return m, m, m
    half = float(stats.t.ppf(0.975, df=len(arr) - 1) * sd / sqrt(len(arr)))
    return m, m - half, m + half


def run_seed(dataset: str, seed: int, locked: dict, force: bool = False) -> dict:
    cache_path = HERE / "logs" / f"conv_{dataset}_{seed}.json"
    cache_path.parent.mkdir(exist_ok=True)
    version = identity(locked)
    if cache_path.exists() and not force:
        cached = json.loads(cache_path.read_text(encoding="utf-8"))
        if (cached.get("version") == version and cached.get("dataset") == dataset
                and cached.get("seed") == seed):
            return cached

    pf_cfg = locked["paftr"]
    r_cfg = locked["ridge"]
    cfg = {**SETTINGS[dataset], "dataset": dataset}
    data = load_dataset(dataset)
    val_graph, val_y, val_idx, test_graph, test_idx = _val_and_test_graphs(data, cfg)

    seed_everything(seed)
    prep, _ = elapsed(_prepare_graph_tensors, data, cfg, dataset)

    # 1) CAAR-B synthesis
    (base_teacher, base_logits), _ = elapsed(
        train_baseline_teacher,
        cfg, prep["target_train"], prep["labels_train"],
        prep["target_val"], prep["labels_val"], prep["target_all"],
        prep["adj_norm"], prep["idx_train"], data, cfg["preep"],
    )
    (cl_base, feat_init_base, labels_syn_base), _ = elapsed(
        _cluster_from_logits, base_logits, prep["target_all"], cfg["nodes"], seed, dataset, False
    )
    seed_everything(seed)
    coarse, _, _ = _upstream_multiview(data, cfg, cl_base, prep["adj_norm"], base_logits)
    feat_caar, _ = elapsed(
        run_baseline_caar_b,
        cfg, feat_init_base, labels_syn_base, coarse,
        prep["target_train"], prep["labels_train"],
        prep["target_val"], prep["labels_val"],
        prep["target_all"], prep["idx_train"], prep["idx_val"], prep["raw_labels"], cfg["postep"],
    )

    # 2) FastClustGDD (Stage 2) synthesis
    seed_everything(seed)
    (ridge_teacher, ridge_logits), _ = elapsed(
        train_fast_teacher,
        cfg, prep["target_train"], prep["labels_train"],
        prep["target_val"], prep["labels_val"], prep["target_all"],
        cfg["classes"], lam=r_cfg["lam"], fast_steps=r_cfg["fast_steps"], lr=r_cfg.get("lr", 0.02),
    )
    (cl_r, feat_init_r, labels_syn_r), _ = elapsed(
        _cluster_from_logits, ridge_logits, prep["target_all"], cfg["nodes"], seed, dataset, True
    )
    adj_syn_s2 = coarsen_adjacency(cl_r, prep["adj_norm"], cfg["nodes"])
    poly_s2 = single_view_polynomial(adj_syn_s2, cfg["postprop_num"], cfg["alpha"])
    p_bar_s2, confidence_s2 = compute_cluster_posteriors(
        cl_r, cfg["nodes"], ridge_logits, prep["idx_train"], pf_cfg["tau"]
    )
    feat_s2 = refine_pa_ftr(
        ridge_teacher, poly_s2, feat_init_r, labels_syn_r, p_bar_s2, confidence_s2,
        prep["labels_train"], cfg["classes"],
        steps=pf_cfg["steps"], lr=pf_cfg["lr"], tau=pf_cfg["tau"],
        hard_scale=pf_cfg["hard_scale"], tail_beta=pf_cfg["tail_beta"],
        lambda_anc=pf_cfg["lambda_anc"],
    )

    arm_specs = {
        "caar_b_600": (feat_caar, labels_syn_base, 600),
        "caar_b_300": (feat_caar, labels_syn_base, 300),
        "stage2_600": (feat_s2, labels_syn_r, 600),
        "stage2_300": (feat_s2, labels_syn_r, 300),
    }
    arm_names = list(arm_specs.keys())
    runs_out = {k: [] for k in arm_names}

    for j in range(5):
        offset = (seed + j) % len(arm_names)
        order = arm_names[offset:] + arm_names[:offset]
        ds_seed = seed * 100 + j
        for arm in order:
            f_syn, y_syn, iters = arm_specs[arm]
            state, fit_res = fit_with_trace(data, cfg, f_syn, y_syn, val_graph, val_y, val_idx, ds_seed, iters)
            test_res = _evaluate_downstream(data, cfg, state, test_graph, test_idx)
            runs_out[arm].append(dict(
                run=j,
                downstream_seed=ds_seed,
                acc=test_res["acc"],
                macro_f1=test_res["macro_f1"],
                tail_recall=test_res["tail_recall"],
                val_best=fit_res["val_best"],
                fit_s=fit_res["fit_s"],
                trace=fit_res["trace"],
            ))

    record = dict(dataset=dataset, seed=seed, runs=runs_out, version=version)
    save_json(cache_path, record)
    print(f"CONV DONE {dataset} seed={seed}", flush=True)

    del data, prep, val_graph, test_graph, base_teacher, ridge_teacher, coarse, feat_caar, feat_s2
    torch.cuda.empty_cache()
    return record


def summarize_and_plot(all_records: dict) -> dict:
    summary = {"datasets": {}, "paired": {}}
    epochs_600 = schedule(600)

    fig, axes = plt.subplots(1, len(DATASETS), figsize=(17.5, 3.6), dpi=300)

    for ax, ds in zip(axes, DATASETS):
        seed_recs = [all_records[(ds, s)] for s in FORMAL_SEEDS]
        arm_per_seed = {arm: [] for arm in ("caar_b_600", "caar_b_300", "stage2_600", "stage2_300")}
        fit_per_seed = {arm: [] for arm in arm_per_seed}
        val_best_caar = []

        traces_caar, traces_s2 = [], []
        for rec in seed_recs:
            for arm in arm_per_seed:
                arm_per_seed[arm].append(float(np.mean([r["acc"] for r in rec["runs"][arm]])))
                fit_per_seed[arm].append(float(np.mean([r["fit_s"] for r in rec["runs"][arm]])))
            val_best_caar.append(float(np.mean([r["val_best"] for r in rec["runs"]["caar_b_600"]])))
            for r in rec["runs"]["caar_b_600"]:
                traces_caar.append([pt[1] * 100.0 for pt in r["trace"]])
            for r in rec["runs"]["stage2_600"]:
                traces_s2.append([pt[1] * 100.0 for pt in r["trace"]])

        target_val_pct = float(np.mean(val_best_caar)) * 100.0 - 0.5
        # Epoch-to-target across all 25 runs per arm
        def _reach_stats(arm_key):
            hit_epochs, hit_times = [], []
            for rec in seed_recs:
                for r in rec["runs"][arm_key]:
                    hit = next(((ep, tm) for ep, vacc, tm in r["trace"] if vacc * 100.0 >= target_val_pct), None)
                    if hit is not None:
                        hit_epochs.append(hit[0])
                        hit_times.append(hit[1])
            return dict(
                target_val_pct=target_val_pct,
                hit_count=len(hit_epochs), total_runs=sum(len(r["runs"][arm_key]) for r in seed_recs),
                hit_rate=len(hit_epochs) / sum(len(r["runs"][arm_key]) for r in seed_recs),
                mean_epoch=float(np.mean(hit_epochs)) if hit_epochs else None,
                mean_s=float(np.mean(hit_times)) if hit_times else None,
            )

        summary["datasets"][ds] = {
            arm: dict(acc=mean_ci([v * 100.0 for v in arm_per_seed[arm]]), fit_s=mean_ci(fit_per_seed[arm]))
            for arm in arm_per_seed
        }
        summary["datasets"][ds]["epoch_to_target"] = {
            "caar_b_600": _reach_stats("caar_b_600"),
            "stage2_600": _reach_stats("stage2_600"),
        }

        # Paired comparisons
        pairs = [
            ("caar_b_300", "caar_b_600"),
            ("stage2_300", "stage2_600"),
            ("stage2_300", "caar_b_300"),
            ("stage2_600", "caar_b_600"),
        ]
        summary["paired"][ds] = {}
        for exp, ctrl in pairs:
            d_pp = [(e - c) * 100.0 for e, c in zip(arm_per_seed[exp], arm_per_seed[ctrl])]
            summary["paired"][ds][f"{exp} - {ctrl}"] = mean_ci(d_pp)

        # Plot validation curve
        arr_c = np.asarray(traces_caar)
        arr_s = np.asarray(traces_s2)
        mc, sc = arr_c.mean(0), arr_c.std(0)
        ms, ss = arr_s.mean(0), arr_s.std(0)
        ax.plot(epochs_600, mc, label="CAAR-B (600ep)", color="#64748b", linewidth=1.7)
        ax.fill_between(epochs_600, mc - sc, mc + sc, color="#64748b", alpha=0.15)
        ax.plot(epochs_600, ms, label="FastClustGDD (600ep)", color="#10b981", linewidth=1.7)
        ax.fill_between(epochs_600, ms - ss, ms + ss, color="#10b981", alpha=0.18)
        ax.axvline(300, color="#ef4444", linestyle="--", linewidth=1.0, alpha=0.8)
        ax.set_title(ds, fontsize=10.5, fontweight="bold")
        ax.set_xlabel("Epoch", fontsize=9)
        if ds == "cora":
            ax.set_ylabel("Validation ACC (%)", fontsize=9.5)
            ax.legend(frameon=False, fontsize=7.5, loc="lower right")
        ax.grid(True, linestyle="--", alpha=0.3)

    plt.tight_layout()
    fig_path = HERE / "fig_convergence.png"
    fig.savefig(fig_path, dpi=300)
    plt.close(fig)

    out_json = HERE / "convergence_results.json"
    summary["version"] = next(iter(all_records.values()))["version"]
    save_json(out_json, summary)
    print(f"Wrote {out_json} and {fig_path}")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    locked = json.loads((HERE / "locked.json").read_text(encoding="utf-8"))
    all_records = {}
    for ds in DATASETS:
        for seed in FORMAL_SEEDS:
            all_records[(ds, seed)] = run_seed(ds, seed, locked, force=args.force)

    summary = summarize_and_plot(all_records)
    print("\n=== FAIR 300 vs 600 EPOCH SUMMARY ===")
    for ds in DATASETS:
        d = summary["datasets"][ds]
        p = summary["paired"][ds]
        e2t_c = d["epoch_to_target"]["caar_b_600"]
        e2t_s = d["epoch_to_target"]["stage2_600"]
        print(
            f"{ds:10s} | caar_600={d['caar_b_600']['acc'][0]:.2f} caar_300={d['caar_b_300']['acc'][0]:.2f} ({p['caar_b_300 - caar_b_600'][0]:+.2f}pp) "
            f"| s2_600={d['stage2_600']['acc'][0]:.2f} s2_300={d['stage2_300']['acc'][0]:.2f} ({p['stage2_300 - stage2_600'][0]:+.2f}pp) "
            f"| s2_300-caar_300={p['stage2_300 - caar_b_300'][0]:+.2f}pp "
            f"| hit_ep caar={e2t_c['mean_epoch']}({e2t_c['hit_rate']:.0%}) s2={e2t_s['mean_epoch']}({e2t_s['hit_rate']:.0%})"
        )


if __name__ == "__main__":
    main()
