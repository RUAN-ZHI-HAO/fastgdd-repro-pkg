"""Upstream distillation with a shared downstream evaluator."""

import argparse
from provenance import identity, save_json

from contextlib import redirect_stdout
import io
import json
from pathlib import Path
from types import SimpleNamespace
import time

import numpy as np
from sklearn.cluster import KMeans, MiniBatchKMeans
import torch

from protocol import (
    DATASETS,
    DEVICE,
    FORMAL_SEEDS,
    HERE,
    SETTINGS,
    elapsed,
    eval_predictions,
    load_dataset,
    seed_everything,
    utils,
)
import clustgdd_agent_induct as induct_agent
import clustgdd_agent_transduct as transduct_agent
from downstream import audit_identity_bypass, downstream_model, fit_downstream
from models.gcn import MLP, MLP_Induct
from runner import _evaluate_downstream, _val_and_test_graphs


def _make_args(dataset: str, seed: int) -> SimpleNamespace:
    cfg = SETTINGS[dataset]
    return SimpleNamespace(
        gpu_id=0,
        dataset=dataset,
        nlayers=2,
        hidden=cfg["hidden"],
        weight_decay=0.0,
        dropout=0.0,
        normalize_features=True,
        keep_ratio=1.0,
        reduction_rate=cfg["reduction_rate"],
        seed=seed,
        sgc=1,
        save=0,
        gctype="clustgdd",
        prop_num=cfg["prop_num"],
        alpha=cfg["alpha"],
        prehidden=256,
        predropout=cfg["predropout"],
        prewd=cfg["prewd"],
        prelr=cfg["prelr"],
        preep=cfg["preep"],
        prenlayers=cfg["prenlayers"],
        cluster_minibatch=1000,
        sp_ratio=cfg["sp_ratio"],
        sp_type=cfg["sp_type"],
        postep=cfg["postep"],
        postprop_num=cfg["postprop_num"],
        postlr_feat=cfg["postlr_feat"],
        postlr_adj=cfg["postlr_adj"],
        postlr_model=cfg["postlr_model"],
        postwd_feat=cfg["postwd_feat"],
        postwd_adj=cfg["postwd_adj"],
        postwd_model=cfg["postwd_model"],
        frcoe=cfg["frcoe"],
        predcoe=cfg["predcoe"],
        csttemp=cfg["csttemp"],
        w1=cfg["w1"],
        w2=cfg["w2"],
        no_refinement=False,
        no_adjsyn=False,
        save_pretrained_output=False,
        save_syn_output=False,
        save_norf=False,
        notopo=False,
        tm_rec=True,
        epochs=2000,
    )


class _PhaseTimer:
    """Non-invasive runtime timer hooks around upstream MLP.fit_with_val and sklearn KMeans."""

    def __init__(self):
        self.teacher_s = 0.0
        self.cluster_s = 0.0

    def __enter__(self):
        self._orig_mlp_fit = MLP.fit_with_val
        self._orig_mlp_ind_fit = MLP_Induct.fit_with_val
        self._orig_km_fit = KMeans.fit
        self._orig_mbkm_fit = MiniBatchKMeans.fit
        timer = self

        def timed_mlp(self_mlp, *a, **kw):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            out = timer._orig_mlp_fit(self_mlp, *a, **kw)
            torch.cuda.synchronize()
            timer.teacher_s += time.perf_counter() - t0
            return out

        def timed_mlp_ind(self_mlp, *a, **kw):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            out = timer._orig_mlp_ind_fit(self_mlp, *a, **kw)
            torch.cuda.synchronize()
            timer.teacher_s += time.perf_counter() - t0
            return out

        def timed_km(self_km, *a, **kw):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            out = timer._orig_km_fit(self_km, *a, **kw)
            torch.cuda.synchronize()
            timer.cluster_s += time.perf_counter() - t0
            return out

        def timed_mbkm(self_km, *a, **kw):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            out = timer._orig_mbkm_fit(self_km, *a, **kw)
            torch.cuda.synchronize()
            timer.cluster_s += time.perf_counter() - t0
            return out

        MLP.fit_with_val = timed_mlp
        MLP_Induct.fit_with_val = timed_mlp_ind
        KMeans.fit = timed_km
        MiniBatchKMeans.fit = timed_mbkm
        # Also patch imported references inside upstream agent modules if any
        transduct_agent.KMeans = KMeans
        transduct_agent.MiniBatchKMeans = MiniBatchKMeans
        induct_agent.KMeans = KMeans
        induct_agent.MiniBatchKMeans = MiniBatchKMeans
        return self

    def __exit__(self, exc_type, exc, tb):
        MLP.fit_with_val = self._orig_mlp_fit
        MLP_Induct.fit_with_val = self._orig_mlp_ind_fit
        KMeans.fit = self._orig_km_fit
        MiniBatchKMeans.fit = self._orig_mbkm_fit


def run_original(compare_identity: bool = False) -> None:
    out_path = HERE / ("adjacency_control.json" if compare_identity else "original_results.json")
    per_seed = []
    aggregate = {}

    for dataset in DATASETS:
        cfg = {**SETTINGS[dataset], "dataset": dataset}
        data = load_dataset(dataset)
        val_graph, val_y, val_idx, test_graph, test_idx = _val_and_test_graphs(data, cfg)
        ds_runs = []

        for seed in FORMAL_SEEDS:
            seed_everything(seed)
            args = _make_args(dataset, seed)
            agent_cls = induct_agent.ClustGDD if cfg["inductive"] else transduct_agent.ClustGDD

            buf = io.StringIO()
            with redirect_stdout(buf):
                agent = agent_cls(data, args, device=DEVICE)

            timer = _PhaseTimer()
            with redirect_stdout(buf), timer:
                if cfg["inductive"]:
                    pc_out, phase1_s = elapsed(agent.pretrained_clustering, data)
                    feat_syn, labels_syn, cluster_labels, target_feat_train, adj_train_norm, labels_train, target_feat_val, labels_val, ebd = pc_out
                    sparsed, sparsify_s = elapsed(
                        agent.graph_sparse, adj_train_norm, args.sp_ratio, ebd, args.sp_type
                    )
                    (compressed, adj_syn), coarsen_s = elapsed(
                        agent.graph_compress, cluster_labels, adj_train_norm, sparsed
                    )
                    feat_syn, refine_s = elapsed(
                        agent.graph_refusion, target_feat_train, target_feat_val, labels_train,
                        labels_val, feat_syn, compressed, labels_syn
                    )
                else:
                    pc_out, phase1_s = elapsed(agent.pretrained_clustering, data)
                    feat_syn, labels_syn, cluster_labels, adj_norm, features, adj, labels, target_feat, idx_train, idx_val, ebd = pc_out
                    sparsed, sparsify_s = elapsed(
                        agent.graph_sparse, adj_norm, args.sp_ratio, ebd, args.sp_type
                    )
                    (compressed, adj_syn), coarsen_s = elapsed(
                        agent.graph_compress, cluster_labels, adj_norm, sparsed
                    )
                    feat_syn, refine_s = elapsed(
                        agent.graph_refusion, target_feat, idx_train, idx_val, labels,
                        feat_syn, compressed, labels_syn
                    )

                def _finalize_adj():
                    dense = adj_syn.detach().to_dense()
                    normed = utils.normalize_adj_tensor(dense)
                    return normed if cfg["inductive"] else utils.normalize_adj_tensor(normed)

                adj_downstream, finalize_s = elapsed(_finalize_adj)

            assert torch.isfinite(feat_syn).all(), f"Non-finite feat_syn on {dataset} seed={seed}"
            assert torch.isfinite(adj_downstream).all(), f"Non-finite adj_syn on {dataset} seed={seed}"

            prop_s = max(0.0, phase1_s - timer.teacher_s - timer.cluster_s)
            distill_s = phase1_s + sparsify_s + coarsen_s + refine_s + finalize_s

            downstream_runs = []
            for j in range(5):
                downstream_seed = seed * 100 + j
                state, fit_metrics = fit_downstream(
                    data, cfg, feat_syn, adj_downstream, labels_syn,
                    val_graph, val_y, val_idx, seed=downstream_seed, iters=600,
                )
                test_metrics = _evaluate_downstream(data, cfg, state, test_graph, test_idx)
                record = dict(downstream_seed=downstream_seed, **fit_metrics, **test_metrics)
                if compare_identity:
                    # fit_downstream resets the RNG for each member of the pair.
                    other, metrics = fit_downstream(
                        data, cfg, feat_syn, None, labels_syn, val_graph, val_y, val_idx,
                        seed=downstream_seed, iters=600,
                    )
                    record["identity"] = {**metrics, **_evaluate_downstream(data, cfg, other, test_graph, test_idx)}
                    record["identity_delta_pp"] = 100 * (record["identity"]["acc"] - record["acc"])
                downstream_runs.append(record)

            seed_rec = dict(
                runs=downstream_runs,
                dataset=dataset,
                seed=seed,
                prop_s=prop_s,
                teacher_s=timer.teacher_s,
                cluster_s=timer.cluster_s,
                sparsify_s=sparsify_s,
                coarsen_s=coarsen_s,
                refine_s=refine_s,
                finalize_s=finalize_s,
                distill_s=distill_s,
                fit_s=float(np.mean([r["fit_s"] for r in downstream_runs])),
                acc=float(np.mean([r["acc"] for r in downstream_runs])),
                macro_f1=float(np.mean([r["macro_f1"] for r in downstream_runs])),
                tail_recall=float(np.mean([r["tail_recall"] for r in downstream_runs])),
            )
            per_seed.append(seed_rec)
            ds_runs.append(seed_rec)
            print(
                f"ORIG {dataset:10s} seed={seed}: distill={distill_s:.3f}s "
                f"(prop={prop_s:.3f} teach={timer.teacher_s:.3f} clus={timer.cluster_s:.3f} "
                f"views={sparsify_s+coarsen_s:.3f} ref={refine_s:.3f}) "
                f"acc={seed_rec['acc']*100:.3f}% tail={seed_rec['tail_recall']*100:.2f}%"
            )

            del agent, feat_syn, adj_downstream, sparsed, compressed
            torch.cuda.empty_cache()

        aggregate[dataset] = {
            k: float(np.mean([r[k] for r in ds_runs]))
            for k in ("prop_s", "teacher_s", "cluster_s", "sparsify_s", "coarsen_s",
                      "refine_s", "finalize_s", "distill_s", "fit_s", "acc", "macro_f1", "tail_recall")
        }
        aggregate[dataset]["views_s"] = aggregate[dataset]["sparsify_s"] + aggregate[dataset]["coarsen_s"]
        if compare_identity:
            aggregate[dataset]["identity_delta_pp"] = float(np.mean([
                run["identity_delta_pp"] for seed_row in ds_runs for run in seed_row["runs"]
            ]))
        del data, val_graph, test_graph
        torch.cuda.empty_cache()

    out = dict(seeds=list(FORMAL_SEEDS), per_seed=per_seed, aggregate=aggregate)
    out["version"] = identity({"compare_identity": compare_identity})
    save_json(out_path, out)
    print("WROTE", out_path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--compare-identity", action="store_true")
    run_original(parser.parse_args().compare_identity)
