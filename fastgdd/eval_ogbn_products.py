"""Reproducible million-scale stress test on ogbn-products (2.45M nodes, 47 classes).

Runs same-machine comparison of FastClustGDD, + PA-FTR, and ClustGDD-Bal (47-view CAAR)
with locked hyperparameters from locked.json. Requires `ogb` and `torch_geometric`.

Usage:
    python fastgdd/eval_ogbn_products.py --seed 15 --n-syn 196 --out fastgdd/ogbn_products_eval.json
"""

import argparse
from contextlib import redirect_stdout
import gc
import io
import json
from pathlib import Path
import time
from products_audit import failure_kind
from types import SimpleNamespace

import numpy as np
import scipy.sparse as sp
import torch

# PyTorch 2.6+ defaults torch.load(weights_only=True), which breaks OGB PyG pickle loading.
_ORIG_TORCH_LOAD = torch.load


def _patched_torch_load(*args, **kwargs):
    kwargs.setdefault("weights_only", False)
    return _ORIG_TORCH_LOAD(*args, **kwargs)


from unittest.mock import patch

from ogb.nodeproppred import PygNodePropPredDataset  # noqa: E402

from clustering import (  # noqa: E402
    build_initial_synthetic,
    class_balanced_kmeans,
    coarsen_adjacency,
    gpu_class_kmeans,
)
from downstream import downstream_model, fit_downstream  # noqa: E402
from fast_teacher import propagate_features, train_baseline_teacher, train_fast_teacher  # noqa: E402
from protocol import DEVICE, HERE, ROOT, elapsed, eval_predictions, seed_everything  # noqa: E402
from refiner import (  # noqa: E402
    compute_cluster_posteriors,
    refine_pa_ftr,
    run_baseline_caar_b,
    single_view_polynomial,
)
from runner import _upstream_multiview  # noqa: E402


def _build_normalized_coo(edge_index: np.ndarray, n_nodes: int, device: str) -> torch.Tensor:
    row, col = edge_index[0], edge_index[1]
    adj = sp.csr_matrix((np.ones(row.shape[0], dtype=np.float32), (row, col)), shape=(n_nodes, n_nodes))
    adj = adj + adj.T
    adj.data[:] = 1.0
    mx = adj + sp.eye(n_nodes, format="csr", dtype=np.float32)
    rowsum = np.array(mx.sum(1)).ravel()
    r_inv = np.power(rowsum, -0.5, where=rowsum > 0)
    r_inv[rowsum == 0] = 0.0
    r_mat = sp.diags(r_inv.astype(np.float32))
    mx = (r_mat @ mx @ r_mat).tocoo()
    indices = torch.from_numpy(np.vstack((mx.row, mx.col)).astype(np.int64))
    values = torch.from_numpy(mx.data.astype(np.float32))
    return torch.sparse_coo_tensor(indices, values, (n_nodes, n_nodes), device=device).coalesce()


def run_products(seed: int = 15, n_syn: int = 196, cache_dir: Path | None = None,
                 out_path: Path | None = None, device: str = DEVICE) -> dict:
    locked = json.loads((HERE / "locked.json").read_text(encoding="utf-8"))
    ridge_cfg = locked["ridge"]
    paftr_cfg = locked["paftr"]

    cache_root = cache_dir or (ROOT / "data" / "ogb-cache")
    # Only the trusted OGB cache needs legacy PyG pickle support.
    with patch.object(torch, "load", _patched_torch_load):
        ds = PygNodePropPredDataset(name="ogbn-products", root=str(cache_root))
    split_idx = ds.get_idx_split()
    g = ds[0]

    n_nodes, n_classes = int(g.num_nodes), int(ds.num_classes)
    feat_np = g.x.numpy().astype(np.float32)
    labels_np = g.y.view(-1).numpy().astype(np.int64)
    idx_tr_np = split_idx["train"].numpy()
    idx_va_np = split_idx["valid"].numpy()
    idx_te_np = split_idx["test"].numpy()
    edge_index = g.edge_index.numpy()
    del ds, g
    gc.collect()

    adj_norm = _build_normalized_coo(edge_index, n_nodes, device)
    del edge_index
    gc.collect()

    cfg = dict(
        dataset="ogbn-products",
        inductive=False,
        nodes=n_syn,
        classes=n_classes,
        prop_num=10,
        postprop_num=10,
        alpha=0.9,
        hidden=256,
        predropout=0.6,
        prelr=0.01,
        prewd=5e-4,
        prenlayers=2,
        preep=1000,
        postep=1000,
        sp_ratio=0.1,
        sp_type="attaw",
        frcoe=1.4,
        predcoe=0.0125,
        csttemp=0.5,
        w1=0.1,
        w2=1.0,
        postlr_feat=1e-4,
        postwd_feat=5e-4,
        postlr_model=1e-2,
        postwd_model=5e-4,
        postlr_adj=1e-4,
        postwd_adj=5e-4,
    )
    data_ns = SimpleNamespace(
        nclass=n_classes,
        feat_full=feat_np,
        adj_full=np.zeros((1, 1), dtype=np.float32),
        idx_train=idx_tr_np,
        idx_val=idx_va_np,
        idx_test=idx_te_np,
        labels_full=labels_np,
        labels_train=labels_np[idx_tr_np],
        labels_val=labels_np[idx_va_np],
        labels_test=labels_np[idx_te_np],
    )

    feat_t = torch.as_tensor(feat_np, dtype=torch.float32, device=device)
    labels_t = torch.as_tensor(labels_np, dtype=torch.long, device=device)
    idx_tr = torch.as_tensor(idx_tr_np, dtype=torch.long, device=device)
    idx_va = torch.as_tensor(idx_va_np, dtype=torch.long, device=device)
    idx_te = torch.as_tensor(idx_te_np, dtype=torch.long, device=device)
    val_graph = (feat_t, adj_norm)

    results = {
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "dataset": "ogbn-products",
        "seed": seed,
        "synthetic_nodes": n_syn,
        "arms": {},
    }

    def save_res():
        if out_path is not None:
            out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

    def eval_syn(feat_syn, labels_syn):
        state, ds_m = fit_downstream(
            data_ns, cfg, feat_syn, None, labels_syn, val_graph, labels_t[idx_va], idx_va,
            seed=seed, iters=600, device=device,
        )
        model = downstream_model(data_ns, cfg, device)
        model.load_state_dict(state)
        model.eval()
        with torch.no_grad():
            out = model(*val_graph)
            pred = out[idx_te].argmax(1).cpu().numpy()
        m = eval_predictions(data_ns.labels_test, pred, n_classes, data_ns.labels_train)
        del model, out
        torch.cuda.empty_cache()
        return dict(
            fit_s=ds_m["fit_s"],
            val_acc=ds_m["val"] * 100.0,
            test_acc=m["acc"] * 100.0,
            macro_f1=m["macro_f1"] * 100.0,
            tail_recall=m["tail_recall"] * 100.0,
        )

    results["timing_protocol"] = "v2_includes_refinement_setup"

    def now():
        torch.cuda.synchronize()
        return time.perf_counter()

    def prepare_refinement(adj, clusters, logits):
        poly = single_view_polynomial(adj, cfg["postprop_num"], cfg["alpha"])
        pb, cf = compute_cluster_posteriors(clusters, n_syn, logits, idx_tr, tau=paftr_cfg["tau"])
        return poly, pb, cf

    # Shared GLS propagation
    seed_everything(seed)
    shared_start = now()
    target_all, prop_s = elapsed(propagate_features, feat_t, adj_norm, cfg["prop_num"], cfg["alpha"])
    target_tr, labels_tr = target_all[idx_tr], labels_t[idx_tr]
    target_va, labels_va = target_all[idx_va], labels_t[idx_va]

    shared_wall = now() - shared_start
    # Arm 1: FastClustGDD
    torch.cuda.reset_peak_memory_stats()
    seed_everything(seed)
    fast_start = now()
    (ft, fl), ft_s = elapsed(
        train_fast_teacher, cfg, target_tr, labels_tr, target_va, labels_va, target_all, n_classes,
        lam=ridge_cfg["lam"], fast_steps=ridge_cfg["fast_steps"], lr=ridge_cfg["lr"], device=device,
    )
    seed_everything(seed)
    (cl_f, ctr_f), km_f_s = elapsed(gpu_class_kmeans, fl, n_syn, seed=seed)
    (fi_f, ls_f), init_f_s = elapsed(build_initial_synthetic, target_all, cl_f, ctr_f, n_syn, device)
    adj_syn_f, co_f_s = elapsed(coarsen_adjacency, cl_f, adj_norm, n_syn)
    (poly_f, pb_f, cf_f), setup_f = elapsed(prepare_refinement, adj_syn_f, cl_f, fl)
    feat_syn_f, pf_s = elapsed(
        refine_pa_ftr, ft, poly_f, fi_f, ls_f, pb_f, cf_f, labels_tr, n_classes,
        steps=paftr_cfg["steps"], lr=paftr_cfg["lr"], tau=paftr_cfg["tau"],
        hard_scale=paftr_cfg["hard_scale"], tail_beta=paftr_cfg["tail_beta"],
        lambda_anc=paftr_cfg["lambda_anc"],
    )
    fast_wall = shared_wall + now() - fast_start
    fast_distill = prop_s + ft_s + km_f_s + init_f_s + co_f_s + setup_f + pf_s
    fast_peak = torch.cuda.max_memory_allocated() / 1e9
    with torch.no_grad():
        fl_m = eval_predictions(data_ns.labels_test, fl[idx_te].argmax(1).cpu().numpy(), n_classes, data_ns.labels_train)
    fast_gcn = eval_syn(feat_syn_f, ls_f)
    results["arms"]["FastClustGDD"] = dict(
        prop_s=prop_s, teacher_s=ft_s, cluster_s=km_f_s + init_f_s, coarsen_s=co_f_s,
        refine_setup_s=setup_f, distill_wall_s=fast_wall,
        refine_s=pf_s, distill_s=fast_distill, peak_gb=fast_peak,
        teacher_acc=fl_m["acc"] * 100.0, gcn=fast_gcn,
    )
    save_res()
    del ft, fl, cl_f, adj_syn_f, poly_f, pb_f, cf_f, fi_f, feat_syn_f, ls_f
    torch.cuda.empty_cache()

    # Arm 2: + PA-FTR
    seed_everything(seed)
    base_start = now()
    with redirect_stdout(io.StringIO()):
        (bt, bl), bt_s = elapsed(
            train_baseline_teacher, cfg, target_tr, labels_tr, target_va, labels_va,
            target_all, adj_norm, idx_tr, data_ns, cfg["preep"], device=device,
        )
    t_c = now()
    bl_np = bl.detach().cpu().numpy()
    cl_b_np, ctr_b = class_balanced_kmeans(bl_np, n_syn, seed=seed, dataset=cfg["dataset"])
    cl_b = torch.as_tensor(cl_b_np, dtype=torch.long, device=device)
    cpu_km_s = now() - t_c
    (fi_b, ls_b), init_b_s = elapsed(build_initial_synthetic, target_all, cl_b, ctr_b, n_syn, device)
    cpu_cluster_s = cpu_km_s + init_b_s
    branch_start = now()
    base_wall = shared_wall + branch_start - base_start
    adj_syn_b, co_b_s = elapsed(coarsen_adjacency, cl_b, adj_norm, n_syn)
    (poly_b, pb_b, cf_b), setup_b = elapsed(prepare_refinement, adj_syn_b, cl_b, bl)
    feat_syn_p1, pf1_s = elapsed(
        refine_pa_ftr, bt, poly_b, fi_b, ls_b, pb_b, cf_b, labels_tr, n_classes,
        steps=paftr_cfg["steps"], lr=paftr_cfg["lr"], tau=paftr_cfg["tau"],
        hard_scale=paftr_cfg["hard_scale"], tail_beta=paftr_cfg["tail_beta"],
        lambda_anc=paftr_cfg["lambda_anc"],
    )
    p1_wall = base_wall + now() - branch_start
    p1_distill = prop_s + bt_s + cpu_cluster_s + co_b_s + setup_b + pf1_s
    with torch.no_grad():
        bl_m = eval_predictions(data_ns.labels_test, bl[idx_te].argmax(1).cpu().numpy(), n_classes, data_ns.labels_train)
    p1_gcn = eval_syn(feat_syn_p1, ls_b)
    results["arms"]["+ PA-FTR"] = dict(
        prop_s=prop_s, teacher_s=bt_s, cluster_s=cpu_cluster_s, coarsen_s=co_b_s,
        refine_setup_s=setup_b, distill_wall_s=p1_wall,
        refine_s=pf1_s, distill_s=p1_distill, teacher_acc=bl_m["acc"] * 100.0, gcn=p1_gcn,
    )
    save_res()
    del bt, adj_syn_b, poly_b, pb_b, cf_b, feat_syn_p1
    torch.cuda.empty_cache()

    # Arm 3: ClustGDD-Bal (47-view CAAR)
    pre_caar_s = prop_s + bt_s + cpu_cluster_s
    stage = "multiview"
    try:
        torch.cuda.reset_peak_memory_stats()
        caar_start = now()
        with redirect_stdout(io.StringIO()):
            coarse_views, sp_s, cmp_s = _upstream_multiview(data_ns, cfg, cl_b, adj_norm, bl)
        del bl
        torch.cuda.empty_cache()
        stage = "caar"
        feat_syn_caar, caar_s = elapsed(
            run_baseline_caar_b, cfg, fi_b, ls_b, coarse_views,
            target_tr, labels_tr, target_va, labels_va, target_all, idx_tr, idx_va, labels_t,
            cfg["postep"], device=device,
        )
        bal_wall = base_wall + now() - caar_start
        bal_distill = pre_caar_s + sp_s + cmp_s + caar_s
        bal_peak = torch.cuda.max_memory_allocated() / 1e9
        stage = "downstream"
        bal_gcn = eval_syn(feat_syn_caar, ls_b)
        results["arms"]["ClustGDD-Bal"] = dict(
            prop_s=prop_s, teacher_s=bt_s, cluster_s=cpu_cluster_s,
            sparse_s=sp_s, compress_s=cmp_s, refine_s=caar_s,
            distill_s=bal_distill, distill_wall_s=bal_wall, peak_gb=bal_peak,
            teacher_acc=bl_m["acc"] * 100.0, gcn=bal_gcn,
        )
    except Exception as exc:
        results["arms"]["ClustGDD-Bal"] = dict(
            stage=stage, error_kind=failure_kind(exc), pre_caar_elapsed_s=pre_caar_s,
            error=f"{type(exc).__name__}: {exc}",
        )
        save_res()
        if failure_kind(exc) == "other" or stage == "downstream":
            raise
        print(f"ClustGDD-Bal failed during {stage}: {failure_kind(exc)}")
    save_res()
    return results


def main():
    parser = argparse.ArgumentParser(description="Run same-machine ogbn-products scalability test.")
    parser.add_argument("--seed", type=int, default=15)
    parser.add_argument("--n-syn", type=int, default=196)
    parser.add_argument("--cache-dir", type=Path, default=None)
    parser.add_argument("--out", type=Path, default=HERE / "ogbn_products_eval.json")
    args = parser.parse_args()
    run_products(seed=args.seed, n_syn=args.n_syn, cache_dir=args.cache_dir, out_path=args.out)
    print(f"WROTE {args.out}")


if __name__ == "__main__":
    main()
