"""Experiment runner for smoke audits, validation-only pilot sweeps, and formal benchmarks."""

import argparse
from provenance import archive, current, identity, marker, save_json, promote_pilot
import json
from pathlib import Path

import numpy as np
import torch

from protocol import (
    DATASETS,
    DEVICE,
    FORMAL_SEEDS,
    HERE,
    PILOT_DATASETS,
    PILOT_SEEDS,
    SETTINGS,
    elapsed,
    eval_predictions,
    load_dataset,
    seed_everything,
    utils,
)
import clustgdd_agent_induct as induct_agent
import clustgdd_agent_transduct as transduct_agent
from clustering import (
    build_initial_synthetic,
    class_balanced_kmeans,
    coarsen_adjacency,
    gpu_class_kmeans,
)
from downstream import audit_identity_bypass, downstream_model, fit_downstream, graph_input
from fast_teacher import (
    audit_ridge_duality,
    propagate_features,
    train_baseline_teacher,
    train_fast_teacher,
)
from refiner import (
    compute_cluster_posteriors,
    refine_pa_ftr,
    run_baseline_caar_b,
    single_view_polynomial,
)


def _log_path(stage: str, dataset: str, seed: int) -> Path:
    (HERE / "logs").mkdir(exist_ok=True)
    return HERE / "logs" / f"{stage}_{dataset}_{seed}.jsonl"


def _ok_path(stage: str, dataset: str, seed: int) -> Path:
    return HERE / "logs" / f"{stage}_{dataset}_{seed}.ok"


def _emit(log_file: Path, event: str, **values) -> None:
    line = json.dumps(dict(event=event, **values), allow_nan=False)
    with open(log_file, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def _prepare_graph_tensors(data, cfg: dict, dataset: str):
    """Prepare propagated node features and normalized training adjacency (no test leakage)."""
    inductive = cfg["inductive"]
    prop_num = cfg["prop_num"]
    alpha = cfg["alpha"]

    if inductive:
        feat_tr, adj_tr_np, y_tr = data.feat_train, data.adj_train, data.labels_train
        feat_va, _, y_va = data.feat_val, data.adj_val, data.labels_val
        feat_tr_t, adj_tr_t, y_tr_t = utils.to_tensor(feat_tr, adj_tr_np, y_tr, device=DEVICE)
        feat_va_t, y_va_t = (
            torch.as_tensor(feat_va, dtype=torch.float32, device=DEVICE),
            torch.as_tensor(y_va, dtype=torch.long, device=DEVICE),
        )
        # Note: upstream inductive uses val_adj for prop_val; avoid touching test_adj.
        adj_va_t = utils.sparse_mx_to_torch_sparse_tensor(data.adj_val).to(DEVICE)
        adj_tr_norm = utils.normalize_adj_tensor(adj_tr_t, sparse=True)
        adj_va_norm = utils.normalize_adj_tensor(adj_va_t, sparse=True)
        target_tr = propagate_features(feat_tr_t, adj_tr_norm, prop_num, alpha)
        target_va = propagate_features(feat_va_t, adj_va_norm, prop_num, alpha)
        return dict(
            inductive=True,
            target_train=target_tr,
            labels_train=y_tr_t,
            target_val=target_va,
            labels_val=y_va_t,
            target_all=target_tr,
            adj_norm=adj_tr_norm,
            idx_train=None,
            idx_val=None,
            raw_labels=y_tr_t,
        )

    feat_t, adj_t, labels_t = utils.to_tensor(data.feat_full, data.adj_full, data.labels_full, device=DEVICE)
    adj_norm = utils.normalize_adj_tensor(adj_t, sparse=True)
    target_all = propagate_features(feat_t, adj_norm, prop_num, alpha)
    idx_tr = torch.as_tensor(data.idx_train, dtype=torch.long, device=DEVICE)
    idx_va = torch.as_tensor(data.idx_val, dtype=torch.long, device=DEVICE)
    return dict(
        inductive=False,
        target_train=target_all[idx_tr],
        labels_train=labels_t[idx_tr],
        target_val=target_all[idx_va],
        labels_val=labels_t[idx_va],
        target_all=target_all,
        adj_norm=adj_norm,
        idx_train=idx_tr,
        idx_val=idx_va,
        raw_labels=labels_t,
    )


def _cluster_from_logits(logits: torch.Tensor, target_train_or_all: torch.Tensor,
                         n_syn: int, seed: int, dataset: str, use_gpu: bool = False):
    if use_gpu:
        cl_t, centers_np = gpu_class_kmeans(logits, n_syn, seed=seed)
    else:
        logits_np = logits.detach().cpu().numpy()
        cl_np, centers_np = class_balanced_kmeans(logits_np, n_syn, seed=seed, dataset=dataset)
        cl_t = torch.as_tensor(cl_np, dtype=torch.long, device=DEVICE)
    feat_syn, labels_syn = build_initial_synthetic(target_train_or_all, cl_t, centers_np, n_syn, DEVICE)
    return cl_t, feat_syn, labels_syn


def _val_and_test_graphs(data, cfg: dict):
    if cfg["inductive"]:
        val_graph = graph_input(data.feat_val, data.adj_val, DEVICE)
        val_idx = None
        test_graph = graph_input(data.feat_test, data.adj_test, DEVICE)
        test_idx = None
    else:
        val_graph = graph_input(data.feat_full, data.adj_full, DEVICE)
        val_idx = torch.as_tensor(data.idx_val, dtype=torch.long, device=DEVICE)
        test_graph = val_graph
        test_idx = torch.as_tensor(data.idx_test, dtype=torch.long, device=DEVICE)
    val_y = torch.as_tensor(data.labels_val, dtype=torch.long, device=DEVICE)
    return val_graph, val_y, val_idx, test_graph, test_idx


def _evaluate_downstream(data, cfg: dict, state: dict, test_graph: tuple, test_idx):
    model = downstream_model(data, cfg, DEVICE)
    model.load_state_dict(state)
    model.eval()
    with torch.no_grad():
        out = model(*test_graph)
        pred = (out if test_idx is None else out[test_idx]).argmax(1).cpu().numpy()
    return eval_predictions(data.labels_test, pred, int(data.nclass), data.labels_train)


def _upstream_multiview(data, cfg: dict, cl_t: torch.Tensor, adj_norm: torch.Tensor,
                        logits: torch.Tensor):
    agent_cls = induct_agent.ClustGDD if cfg["inductive"] else transduct_agent.ClustGDD
    agent = agent_cls.__new__(agent_cls)
    agent.data = data
    agent.device = DEVICE
    views, sparsify_s = elapsed(agent.graph_sparse, adj_norm, cfg["sp_ratio"], logits, cfg["sp_type"])
    (coarse, _), compress_s = elapsed(agent.graph_compress, cl_t, adj_norm, views)
    return coarse, sparsify_s, compress_s


def run_smoke(datasets: tuple[str, ...], seed: int = 15) -> None:
    for dataset in datasets:
        cfg = {**SETTINGS[dataset], "dataset": dataset}
        log_file = _log_path("smoke", dataset, seed)
        if log_file.exists():
            archive(log_file)
            log_file.write_text("", encoding="utf8")
        seed_everything(seed)
        data = load_dataset(dataset)
        prep, prop_s = elapsed(_prepare_graph_tensors, data, cfg, dataset)
        val_graph, val_y, val_idx, _, _ = _val_and_test_graphs(data, cfg)

        duality_err = audit_ridge_duality(prep["target_train"], prep["labels_train"], cfg["classes"], lam=1.0)
        if not duality_err < 1e-4:
            raise ValueError(f"Ridge duality mismatch on {dataset}: {duality_err}")

        # Baseline teacher + PA-FTR audit
        (base_teacher, base_logits), t_base = elapsed(
            train_baseline_teacher,
            cfg,
            prep["target_train"],
            prep["labels_train"],
            prep["target_val"],
            prep["labels_val"],
            prep["target_all"],
            prep["adj_norm"],
            prep["idx_train"],
            data,
            12,
        )
        (cl_base, feat_init_base, labels_syn_base), c_base = elapsed(
            _cluster_from_logits, base_logits, prep["target_all"], cfg["nodes"], seed, dataset
        )
        adj_syn_base, co_base = elapsed(coarsen_adjacency, cl_base, prep["adj_norm"], cfg["nodes"])
        poly_base = single_view_polynomial(adj_syn_base, cfg["postprop_num"], cfg["alpha"])
        p_bar_base, confidence_base = compute_cluster_posteriors(
            cl_base, cfg["nodes"], base_logits, prep["idx_train"], tau=1.5
        )
        feat_paftr_base, r_paftr = elapsed(
            refine_pa_ftr,
            base_teacher,
            poly_base,
            feat_init_base,
            labels_syn_base,
            p_bar_base,
            confidence_base,
            prep["labels_train"],
            cfg["classes"],
            steps=10,
            audit=True,
        )

        # Fast Ridge-SVD teacher + GPU clustering + PA-FTR audit
        (ridge_teacher, ridge_logits), t_ridge = elapsed(
            train_fast_teacher,
            cfg,
            prep["target_train"],
            prep["labels_train"],
            prep["target_val"],
            prep["labels_val"],
            prep["target_all"],
            cfg["classes"],
            lam=1.0,
            fast_steps=150,
        )
        (cl_r, feat_init_r, labels_syn_r), c_r = elapsed(
            _cluster_from_logits, ridge_logits, prep["target_all"], cfg["nodes"], seed, dataset, True
        )
        adj_syn_r = coarsen_adjacency(cl_r, prep["adj_norm"], cfg["nodes"])
        poly_r = single_view_polynomial(adj_syn_r, cfg["postprop_num"], cfg["alpha"])
        p_bar_r, confidence_r = compute_cluster_posteriors(
            cl_r, cfg["nodes"], ridge_logits, prep["idx_train"], tau=1.0
        )
        feat_ridge_paftr, r_ridge_paftr = elapsed(
            refine_pa_ftr,
            ridge_teacher,
            poly_r,
            feat_init_r,
            labels_syn_r,
            p_bar_r,
            confidence_r,
            prep["labels_train"],
            cfg["classes"],
            steps=10,
            tau=1.0,
            audit=True,
        )

        with torch.no_grad():
            base_val_acc = float((base_teacher(prep["target_val"], mode="e")[1].argmax(1) == prep["labels_val"]).float().mean().item())
            fast_val_acc = float((ridge_teacher(prep["target_val"], mode="e")[1].argmax(1) == prep["labels_val"]).float().mean().item())

        id_out_delta, id_grad_delta = audit_identity_bypass(data, cfg, feat_ridge_paftr, cfg["nodes"])
        _, m_hard = fit_downstream(
            data, cfg, feat_ridge_paftr, None, labels_syn_r, val_graph, val_y, val_idx, seed, iters=11
        )
        _, m_soft = fit_downstream(
            data, cfg, feat_ridge_paftr, None, labels_syn_r, val_graph, val_y, val_idx, seed,
            iters=11, soft_targets=p_bar_r, soft_alpha=0.5, soft_tau=1.0,
        )
        assert np.isfinite(m_hard["val"]) and np.isfinite(m_soft["val"])

        summary = dict(
            dataset=dataset,
            seed=seed,
            duality_err=duality_err, audit_rows=min(256, len(prep["target_train"])),
            duality_limit=1e-4, **identity({}),
            id_out_delta=id_out_delta,
            id_grad_delta=id_grad_delta,
            prop_s=prop_s,
            base_teacher_s=t_base,
            fast_teacher_s=t_ridge,
            gpu_cluster_s=c_r,
            paftr_s=r_paftr,
            base_teacher_val=base_val_acc,
            fast_teacher_val=fast_val_acc,
            val_hard=m_hard["val"],
            val_soft=m_soft["val"],
        )
        _emit(log_file, "smoke", **summary)
        print("SMOKE OK", json.dumps(summary))
        del data, prep, val_graph, base_teacher, ridge_teacher, feat_paftr_base, feat_ridge_paftr
        torch.cuda.empty_cache()


def run_pilot(datasets: tuple[str, ...] = PILOT_DATASETS, seeds: tuple[int, ...] = PILOT_SEEDS) -> None:
    """Validation-only sweep for PA-FTR and FastTeacher+GPU-KMeans; locks best config."""
    paftr_grid = [
        dict(hard_scale=hs, tau=1.0, tail_beta=0.25, steps=st, lr=lr, lambda_anc=0.4)
        for hs in (0.5, 1.0)
        for st in (35, 50, 60)
        for lr in (0.05, 0.08)
    ]
    ridge_grid = [
        dict(lam=lam, fast_steps=fsteps, lr=0.02)
        for lam in (1.0, 10.0)
        for fsteps in (150, 250)
    ]

    caar_scores = {ds: [] for ds in datasets}
    caar_times = {ds: [] for ds in datasets}
    base_teacher_vals = {ds: [] for ds in datasets}
    paftr_scores = {i: {ds: [] for ds in datasets} for i in range(len(paftr_grid))}
    paftr_times = {i: {ds: [] for ds in datasets} for i in range(len(paftr_grid))}

    for dataset in datasets:
        cfg = {**SETTINGS[dataset], "dataset": dataset}
        data = load_dataset(dataset)
        val_graph, val_y, val_idx, _, _ = _val_and_test_graphs(data, cfg)
        for seed in seeds:
            log_file = _log_path("pilot", dataset, seed)
            if log_file.exists():
                archive(log_file)
                log_file.write_text("", encoding="utf8")
            seed_everything(seed)
            prep, prop_s = elapsed(_prepare_graph_tensors, data, cfg, dataset)
            (base_teacher, base_logits), teacher_s = elapsed(
                train_baseline_teacher,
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
            )
            with torch.no_grad():
                bt_val = float((base_teacher(prep["target_val"], mode="e")[1].argmax(1) == prep["labels_val"]).float().mean().item())
            base_teacher_vals[dataset].append(bt_val)

            (cl_t, feat_init, labels_syn), cluster_s = elapsed(
                _cluster_from_logits, base_logits, prep["target_all"], cfg["nodes"], seed, dataset
            )
            # Arm caar_b baseline
            coarse, sp_s, co_s = _upstream_multiview(data, cfg, cl_t, prep["adj_norm"], base_logits)
            feat_caar, caar_s = elapsed(
                run_baseline_caar_b,
                cfg,
                feat_init,
                labels_syn,
                coarse,
                prep["target_train"],
                prep["labels_train"],
                prep["target_val"],
                prep["labels_val"],
                prep["target_all"],
                prep["idx_train"],
                prep["idx_val"],
                prep["raw_labels"],
                cfg["postep"],
            )
            distill_caar = prop_s + teacher_s + cluster_s + sp_s + co_s + caar_s
            vals_caar = [
                fit_downstream(data, cfg, feat_caar, None, labels_syn, val_graph, val_y, val_idx, seed * 100 + j)[1]["val"]
                for j in range(2)
            ]
            caar_scores[dataset].append(float(np.mean(vals_caar)))
            caar_times[dataset].append(distill_caar)
            _emit(log_file, "pilot_caar_b", dataset=dataset, seed=seed,
                  teacher_val=bt_val, val_runs=vals_caar, val=float(np.mean(vals_caar)), distill_s=distill_caar)

            # Single-view coarsened graph for PA-FTR sweep
            adj_syn, sv_co_s = elapsed(coarsen_adjacency, cl_t, prep["adj_norm"], cfg["nodes"])
            poly, poly_s = elapsed(single_view_polynomial, adj_syn, cfg["postprop_num"], cfg["alpha"])

            for idx, hp in enumerate(paftr_grid):
                seed_everything(seed)
                (p_bar, confidence), post_s = elapsed(
                    compute_cluster_posteriors, cl_t, cfg["nodes"], base_logits, prep["idx_train"], hp["tau"]
                )
                feat_pf, ref_s = elapsed(
                    refine_pa_ftr,
                    base_teacher,
                    poly,
                    feat_init,
                    labels_syn,
                    p_bar,
                    confidence,
                    prep["labels_train"],
                    cfg["classes"],
                    steps=hp["steps"],
                    lr=hp["lr"],
                    tau=hp["tau"],
                    hard_scale=hp["hard_scale"],
                    tail_beta=hp["tail_beta"], lambda_anc=hp["lambda_anc"],
                )
                distill_pf = prop_s + teacher_s + cluster_s + sv_co_s + poly_s + post_s + ref_s
                vals_pf = [
                    fit_downstream(data, cfg, feat_pf, None, labels_syn, val_graph, val_y, val_idx, seed * 100 + j)[1]["val"]
                    for j in range(2)
                ]
                paftr_scores[idx][dataset].append(float(np.mean(vals_pf)))
                paftr_times[idx][dataset].append(distill_pf)
                _emit(log_file, "pilot_paftr", dataset=dataset, seed=seed, cfg_idx=idx, **hp,
                      val_runs=vals_pf, val=float(np.mean(vals_pf)), distill_s=distill_pf)

            print(f"[pilot PA-FTR] {dataset} seed={seed} caar_b={np.mean(vals_caar):.4f} ({distill_caar:.2f}s) teacher_val={bt_val:.4f}")
            del prep, base_teacher, base_logits, coarse, feat_caar
            torch.cuda.empty_cache()
        del data, val_graph
        torch.cuda.empty_cache()

    # Select best PA-FTR config by worst-case validation ACC delta vs caar_b
    paftr_ranking = []
    for idx, hp in enumerate(paftr_grid):
        deltas = {
            ds: (float(np.mean(paftr_scores[idx][ds])) - float(np.mean(caar_scores[ds]))) * 100.0
            for ds in datasets
        }
        worst_pp = min(deltas.values())
        mean_pp = float(np.mean(list(deltas.values())))
        paftr_ranking.append((worst_pp, mean_pp, idx, hp, deltas))
    paftr_ranking.sort(key=lambda x: (x[0], x[1]), reverse=True)
    best_worst_pp, _, best_pf_idx, best_paftr, best_pf_deltas = paftr_ranking[0]
    print("PA-FTR best:", best_paftr, "deltas_pp:", {k: round(v, 3) for k, v in best_pf_deltas.items()})

    # Sweep FastTeacher + GPU clustering configs using best_paftr
    ridge_scores = {i: {ds: [] for ds in datasets} for i in range(len(ridge_grid))}
    ridge_times = {i: {ds: [] for ds in datasets} for i in range(len(ridge_grid))}
    ridge_teacher_vals = {i: {ds: [] for ds in datasets} for i in range(len(ridge_grid))}
    for dataset in datasets:
        cfg = {**SETTINGS[dataset], "dataset": dataset}
        data = load_dataset(dataset)
        val_graph, val_y, val_idx, _, _ = _val_and_test_graphs(data, cfg)
        for seed in seeds:
            log_file = _log_path("pilot", dataset, seed)
            seed_everything(seed)
            prep, prop_s = elapsed(_prepare_graph_tensors, data, cfg, dataset)
            for idx, rp in enumerate(ridge_grid):
                seed_everything(seed)
                (r_teacher, r_logits), t_s = elapsed(
                    train_fast_teacher,
                    cfg,
                    prep["target_train"],
                    prep["labels_train"],
                    prep["target_val"],
                    prep["labels_val"],
                    prep["target_all"],
                    cfg["classes"],
                    lam=rp["lam"],
                    fast_steps=rp["fast_steps"], lr=rp["lr"],
                )
                with torch.no_grad():
                    rt_val = float((r_teacher(prep["target_val"], mode="e")[1].argmax(1) == prep["labels_val"]).float().mean().item())
                ridge_teacher_vals[idx][dataset].append(rt_val)

                (cl_r, feat_r, labels_r), cl_s = elapsed(
                    _cluster_from_logits, r_logits, prep["target_all"], cfg["nodes"], seed, dataset, True
                )
                adj_syn_r, co_s = elapsed(coarsen_adjacency, cl_r, prep["adj_norm"], cfg["nodes"])
                poly_r, po_s = elapsed(single_view_polynomial, adj_syn_r, cfg["postprop_num"], cfg["alpha"])
                (p_bar_r, confidence_r), pb_s = elapsed(
                    compute_cluster_posteriors, cl_r, cfg["nodes"], r_logits, prep["idx_train"], best_paftr["tau"]
                )
                feat_ref, ref_s = elapsed(
                    refine_pa_ftr,
                    r_teacher,
                    poly_r,
                    feat_r,
                    labels_r,
                    p_bar_r,
                    confidence_r,
                    prep["labels_train"],
                    cfg["classes"],
                    steps=best_paftr["steps"],
                    lr=best_paftr["lr"],
                    tau=best_paftr["tau"],
                    hard_scale=best_paftr["hard_scale"],
                    tail_beta=best_paftr["tail_beta"], lambda_anc=best_paftr["lambda_anc"],
                )
                distill_s = prop_s + t_s + cl_s + co_s + po_s + pb_s + ref_s
                vals_r = [
                    fit_downstream(data, cfg, feat_ref, None, labels_r, val_graph, val_y, val_idx, seed * 100 + j)[1]["val"]
                    for j in range(2)
                ]
                ridge_scores[idx][dataset].append(float(np.mean(vals_r)))
                ridge_times[idx][dataset].append(distill_s)
                _emit(log_file, "pilot_ridge", dataset=dataset, seed=seed, cfg_idx=idx, **rp,
                      teacher_val=rt_val, teacher_s=t_s, cluster_s=cl_s,
                      val_runs=vals_r, val=float(np.mean(vals_r)), distill_s=distill_s)
            del prep
            torch.cuda.empty_cache()
        del data, val_graph
        torch.cuda.empty_cache()

    ridge_ranking = []
    for idx, rp in enumerate(ridge_grid):
        deltas_vs_stage1 = {
            ds: (float(np.mean(ridge_scores[idx][ds])) - float(np.mean(paftr_scores[best_pf_idx][ds]))) * 100.0
            for ds in datasets
        }
        deltas_vs_caar = {
            ds: (float(np.mean(ridge_scores[idx][ds])) - float(np.mean(caar_scores[ds]))) * 100.0
            for ds in datasets
        }
        t_gaps = {
            ds: (float(np.mean(ridge_teacher_vals[idx][ds])) - float(np.mean(base_teacher_vals[ds]))) * 100.0
            for ds in datasets
        }
        worst_vs_caar = min(deltas_vs_caar.values())
        mean_vs_caar = float(np.mean(list(deltas_vs_caar.values())))
        ridge_ranking.append((worst_vs_caar, mean_vs_caar, idx, rp, deltas_vs_stage1, deltas_vs_caar, t_gaps))
    ridge_ranking.sort(key=lambda x: (x[0], x[1]), reverse=True)
    _, _, best_r_idx, best_ridge, best_r_s1_deltas, best_r_caar_deltas, best_t_gaps = ridge_ranking[0]
    print("FastTeacher best:", best_ridge,
          "teacher_gap_pp:", {k: round(v, 3) for k, v in best_t_gaps.items()},
          "vs_caar_pp:", {k: round(v, 3) for k, v in best_r_caar_deltas.items()})

    locked = dict(
        paftr=best_paftr,
        ridge=best_ridge,
        stage3=dict(iters=300, soft_alpha=0.5, soft_tau=best_paftr["tau"]),
        pilot_summary=dict(
            caar_b_val={ds: float(np.mean(caar_scores[ds])) for ds in datasets},
            caar_b_distill_s={ds: float(np.mean(caar_times[ds])) for ds in datasets},
            stage1_val={ds: float(np.mean(paftr_scores[best_pf_idx][ds])) for ds in datasets},
            stage1_distill_s={ds: float(np.mean(paftr_times[best_pf_idx][ds])) for ds in datasets},
            stage1_deltas_pp=best_pf_deltas,
            stage2_val={ds: float(np.mean(ridge_scores[best_r_idx][ds])) for ds in datasets},
            stage2_distill_s={ds: float(np.mean(ridge_times[best_r_idx][ds])) for ds in datasets},
            stage2_teacher_gap_pp=best_t_gaps,
            stage2_deltas_vs_stage1_pp=best_r_s1_deltas,
            stage2_deltas_vs_caar_pp=best_r_caar_deltas,
        ),
    )
    locked["pilot_protocol"] = dict(datasets=list(datasets), seeds=list(seeds), code_sha256=identity({})["code_sha256"])

    full = sorted(datasets) == sorted(PILOT_DATASETS) and sorted(seeds) == sorted(PILOT_SEEDS)
    promote_pilot(HERE, locked, full)
    print("Pilot passed. Run --formal to refresh all logs.")


def run_formal(datasets: tuple[str, ...], seeds: tuple[int, ...], force: bool = False) -> None:
    locked_path = HERE / "locked.json"
    if not locked_path.exists():
        raise FileNotFoundError("locked.json missing; run --stage pilot first.")
    locked = json.loads(locked_path.read_text(encoding="utf-8"))
    version = identity(locked)
    pf_cfg = locked["paftr"]
    r_cfg = locked["ridge"]
    s3_cfg = locked["stage3"]

    for dataset in datasets:
        cfg = {**SETTINGS[dataset], "dataset": dataset}
        data = load_dataset(dataset)
        val_graph, val_y, val_idx, test_graph, test_idx = _val_and_test_graphs(data, cfg)

        for seed in seeds:
            ok_file = _ok_path("formal", dataset, seed)
            log_file = _log_path("formal", dataset, seed)
            if not force and current(log_file, version):
                print(f"SKIP formal {dataset} seed={seed} (verified cache)")
                continue
            final_log = log_file
            log_file = final_log.with_suffix(".jsonl.partial")
            log_file.write_text("", encoding="utf-8")

            seed_everything(seed)
            prep, prop_s = elapsed(_prepare_graph_tensors, data, cfg, dataset)

            # Baseline Teacher + Clustering (shared between caar_b and stage1_paftr)
            (base_teacher, base_logits), base_teacher_s = elapsed(
                train_baseline_teacher,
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
            )
            (cl_base, feat_init_base, labels_syn_base), base_cluster_s = elapsed(
                _cluster_from_logits, base_logits, prep["target_all"], cfg["nodes"], seed, dataset
            )

            # Arm 1: caar_b
            seed_everything(seed)
            coarse, sp_s, mv_co_s = _upstream_multiview(data, cfg, cl_base, prep["adj_norm"], base_logits)
            feat_caar, caar_s = elapsed(
                run_baseline_caar_b,
                cfg,
                feat_init_base,
                labels_syn_base,
                coarse,
                prep["target_train"],
                prep["labels_train"],
                prep["target_val"],
                prep["labels_val"],
                prep["target_all"],
                prep["idx_train"],
                prep["idx_val"],
                prep["raw_labels"],
                cfg["postep"],
            )
            _emit(
                log_file, "synthesis", dataset=dataset, seed=seed, arm="caar_b",
                prop_s=prop_s, teacher_s=base_teacher_s, cluster_s=base_cluster_s,
                sparsify_s=sp_s, coarsen_s=mv_co_s, refine_s=caar_s,
                distill_s=prop_s + base_teacher_s + base_cluster_s + sp_s + mv_co_s + caar_s,
                nodes=cfg["nodes"],
            )

            # Arm 2: stage1_paftr
            seed_everything(seed)
            adj_syn_s1, s1_co_s = elapsed(coarsen_adjacency, cl_base, prep["adj_norm"], cfg["nodes"])
            poly_s1, s1_poly_s = elapsed(single_view_polynomial, adj_syn_s1, cfg["postprop_num"], cfg["alpha"])
            (p_bar_s1, confidence_s1), s1_pb_s = elapsed(
                compute_cluster_posteriors, cl_base, cfg["nodes"], base_logits, prep["idx_train"], pf_cfg["tau"]
            )
            feat_s1, s1_ref_s = elapsed(
                refine_pa_ftr,
                base_teacher,
                poly_s1,
                feat_init_base,
                labels_syn_base,
                p_bar_s1,
                confidence_s1,
                prep["labels_train"],
                cfg["classes"],
                steps=pf_cfg["steps"],
                lr=pf_cfg["lr"],
                tau=pf_cfg["tau"],
                hard_scale=pf_cfg["hard_scale"],
                tail_beta=pf_cfg["tail_beta"],
                lambda_anc=pf_cfg["lambda_anc"],
            )
            _emit(
                log_file, "synthesis", dataset=dataset, seed=seed, arm="stage1_paftr",
                prop_s=prop_s, teacher_s=base_teacher_s, cluster_s=base_cluster_s,
                sparsify_s=0.0, coarsen_s=s1_co_s + s1_poly_s, refine_s=s1_pb_s + s1_ref_s,
                distill_s=prop_s + base_teacher_s + base_cluster_s + s1_co_s + s1_poly_s + s1_pb_s + s1_ref_s,
                nodes=cfg["nodes"],
            )

            # Arm 3: stage2_ridge_paftr (+ stage3 synthetic graph reuse)
            seed_everything(seed)
            (ridge_teacher, ridge_logits), ridge_teacher_s = elapsed(
                train_fast_teacher,
                cfg,
                prep["target_train"],
                prep["labels_train"],
                prep["target_val"],
                prep["labels_val"],
                prep["target_all"],
                cfg["classes"],
                lam=r_cfg["lam"],
                fast_steps=r_cfg["fast_steps"],
                lr=r_cfg.get("lr", 0.02),
            )
            (cl_r, feat_init_r, labels_syn_r), ridge_cluster_s = elapsed(
                _cluster_from_logits, ridge_logits, prep["target_all"], cfg["nodes"], seed, dataset, True
            )
            adj_syn_s2, s2_co_s = elapsed(coarsen_adjacency, cl_r, prep["adj_norm"], cfg["nodes"])
            poly_s2, s2_poly_s = elapsed(single_view_polynomial, adj_syn_s2, cfg["postprop_num"], cfg["alpha"])
            (p_bar_s2, confidence_s2), s2_pb_s = elapsed(
                compute_cluster_posteriors, cl_r, cfg["nodes"], ridge_logits, prep["idx_train"], pf_cfg["tau"]
            )
            feat_s2, s2_ref_s = elapsed(
                refine_pa_ftr,
                ridge_teacher,
                poly_s2,
                feat_init_r,
                labels_syn_r,
                p_bar_s2,
                confidence_s2,
                prep["labels_train"],
                cfg["classes"],
                steps=pf_cfg["steps"],
                lr=pf_cfg["lr"],
                tau=pf_cfg["tau"],
                hard_scale=pf_cfg["hard_scale"],
                tail_beta=pf_cfg["tail_beta"],
                lambda_anc=pf_cfg["lambda_anc"],
            )
            s2_distill_s = prop_s + ridge_teacher_s + ridge_cluster_s + s2_co_s + s2_poly_s + s2_pb_s + s2_ref_s
            _emit(
                log_file, "synthesis", dataset=dataset, seed=seed, arm="stage2_ridge_paftr",
                prop_s=prop_s, teacher_s=ridge_teacher_s, cluster_s=ridge_cluster_s,
                sparsify_s=0.0, coarsen_s=s2_co_s + s2_poly_s, refine_s=s2_pb_s + s2_ref_s,
                distill_s=s2_distill_s, nodes=cfg["nodes"],
            )
            for s3_arm in ("stage3_gcn300_hard", "stage3_gcn300_soft"):
                _emit(
                    log_file, "synthesis", dataset=dataset, seed=seed, arm=s3_arm,
                    prop_s=prop_s, teacher_s=ridge_teacher_s, cluster_s=ridge_cluster_s,
                    sparsify_s=0.0, coarsen_s=s2_co_s + s2_poly_s, refine_s=s2_pb_s + s2_ref_s,
                    distill_s=s2_distill_s, nodes=cfg["nodes"],
                )

            # Paired 5-run downstream evaluation
            arm_inputs = {
                "caar_b": (feat_caar, labels_syn_base, 600, None, 0.0),
                "stage1_paftr": (feat_s1, labels_syn_base, 600, None, 0.0),
                "stage2_ridge_paftr": (feat_s2, labels_syn_r, 600, None, 0.0),
                "stage3_gcn300_hard": (feat_s2, labels_syn_r, s3_cfg["iters"], None, 0.0),
                "stage3_gcn300_soft": (feat_s2, labels_syn_r, s3_cfg["iters"], p_bar_s2, s3_cfg["soft_alpha"]),
            }
            arm_names = list(arm_inputs.keys())
            for j in range(5):
                offset = (seed + j) % len(arm_names)
                order = arm_names[offset:] + arm_names[:offset]
                downstream_seed = seed * 100 + j
                for arm in order:
                    f_syn, y_syn, iters, s_tgt, s_alpha = arm_inputs[arm]
                    state, fit_metrics = fit_downstream(
                        data, cfg, f_syn, None, y_syn, val_graph, val_y, val_idx,
                        seed=downstream_seed, iters=iters, soft_targets=s_tgt,
                        soft_alpha=s_alpha, soft_tau=s3_cfg["soft_tau"],
                    )
                    test_metrics = _evaluate_downstream(data, cfg, state, test_graph, test_idx)
                    _emit(
                        log_file, "downstream", dataset=dataset, seed=seed, run=j, arm=arm,
                        downstream_seed=downstream_seed, **fit_metrics, **test_metrics,
                    )

            archive(final_log)
            log_file.replace(final_log)
            save_json(ok_file, marker(final_log, version))
            print(f"DONE formal {dataset} seed={seed}")
            del prep, base_teacher, base_logits, ridge_teacher, ridge_logits, coarse, feat_caar, feat_s1, feat_s2
            torch.cuda.empty_cache()

        del data, val_graph, test_graph
        torch.cuda.empty_cache()


def main() -> None:
    parser = argparse.ArgumentParser(description="FastClustGDD unified runner.")
    parser.add_argument("--stage", choices=("smoke", "pilot", "formal"), required=True)
    parser.add_argument("--datasets", nargs="+", default=None, choices=DATASETS)
    parser.add_argument("--seeds", nargs="+", type=int, default=None)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    if args.stage == "smoke":
        run_smoke(tuple(args.datasets) if args.datasets else DATASETS, seed=args.seeds[0] if args.seeds else 15)
    elif args.stage == "pilot":
        run_pilot(
            tuple(args.datasets) if args.datasets else PILOT_DATASETS,
            tuple(args.seeds) if args.seeds else PILOT_SEEDS,
        )
    else:
        run_formal(
            tuple(args.datasets) if args.datasets else DATASETS,
            tuple(args.seeds) if args.seeds else FORMAL_SEEDS,
            force=args.force,
        )


if __name__ == "__main__":
    main()
