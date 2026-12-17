"""PA-FTR single-view refiner and Arm-B CAAR baseline for FastClustGDD."""

from copy import deepcopy

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.gcn import MLP, MLP_Induct
from protocol import DEVICE, validate_now


def single_view_polynomial(adj_syn: torch.Tensor, steps: int, alpha: float) -> torch.Tensor:
    """Precompute M = (1 - a) sum_{t=0}^{steps-1} a^t A_syn^t on synthetic graph."""
    n = adj_syn.shape[0]
    eye = torch.eye(n, device=adj_syn.device, dtype=adj_syn.dtype)
    transition = alpha * adj_syn
    power = eye
    poly = (1.0 - alpha) * power
    for _ in range(1, steps):
        power = transition @ power
        poly = poly + (1.0 - alpha) * power
    return poly


def multi_view_polynomials(graphs: list[torch.Tensor], steps: int, alpha: float) -> torch.Tensor:
    with torch.no_grad():
        transition = alpha * torch.stack([g.to_dense() for g in graphs])
        eye = torch.eye(transition.shape[-1], device=transition.device, dtype=transition.dtype)
        power = eye.expand_as(transition).contiguous()
        poly = (1.0 - alpha) * power
        for _ in range(1, steps):
            power = torch.bmm(transition, power)
            poly.add_(power, alpha=1.0 - alpha)
    return poly


def _weighted_polynomial(graphs: list[torch.Tensor], weights: list[torch.Tensor],
                         steps: int, alpha: float) -> torch.Tensor:
    edges = torch.stack([g.to_dense() for g in graphs])
    transition = alpha * (torch.stack(weights) * edges)
    eye = torch.eye(transition.shape[-1], device=edges.device, dtype=edges.dtype)
    power = eye.expand_as(transition).contiguous()
    poly = (1.0 - alpha) * power
    for _ in range(1, steps):
        power = torch.bmm(transition, power)
        poly = poly + (1.0 - alpha) * power
    return poly


def _consistency_loss(out_list: list[torch.Tensor], temp: float) -> torch.Tensor:
    ps = [torch.softmax(p, dim=1) for p in out_list]
    avg_p = sum(ps) / len(ps)
    sharp_p = (torch.pow(avg_p, 1.0 / temp) / torch.sum(torch.pow(avg_p, 1.0 / temp), dim=1, keepdim=True)).detach()
    loss = sum(torch.sum((p - sharp_p).pow(2).sum(1)) for p in ps) / len(ps)
    return temp * loss


@torch.no_grad()
def compute_cluster_posteriors(cluster_labels: torch.Tensor, n_syn: int,
                               logits: torch.Tensor, train_idx: torch.Tensor | None,
                               tau: float = 1.5):
    """Compute per-cluster mean soft teacher posteriors and confidence scores (no test labels used)."""
    probs = F.softmax(logits / tau, dim=-1)
    nclass = probs.shape[1]

    all_sums = torch.zeros((n_syn, nclass), dtype=probs.dtype, device=probs.device)
    all_sums.index_add_(0, cluster_labels.long(), probs)
    all_counts = torch.bincount(cluster_labels.long(), minlength=n_syn).float().clamp_min(1.0)
    all_mean = all_sums / all_counts.unsqueeze(1)

    if train_idx is not None:
        tr_cl = cluster_labels[train_idx].long()
        tr_probs = probs[train_idx]
        tr_sums = torch.zeros_like(all_sums)
        tr_sums.index_add_(0, tr_cl, tr_probs)
        tr_counts = torch.bincount(tr_cl, minlength=n_syn).float()
        has_tr = tr_counts > 0
        p_bar = torch.where(has_tr.unsqueeze(1), tr_sums / tr_counts.clamp_min(1.0).unsqueeze(1), all_mean)
    else:
        p_bar = all_mean

    p_bar = p_bar.clamp_min(1e-8)
    p_bar = p_bar / p_bar.sum(dim=-1, keepdim=True)
    confidence = p_bar.max(dim=-1).values
    return p_bar, confidence


def refine_pa_ftr(teacher: nn.Module, poly: torch.Tensor,
                  initial_feat: torch.Tensor, syn_labels: torch.Tensor,
                  p_bar: torch.Tensor, confidence: torch.Tensor,
                  train_labels: torch.Tensor, nclass: int,
                  steps: int = 35, lr: float = 0.05, tau: float = 1.0,
                  hard_scale: float = 1.0, tail_beta: float = 0.25,
                  lambda_anc: float = 0.1, audit: bool = False) -> torch.Tensor:
    """Posterior-Anchored Frozen-Teacher Refinement on single coarsened view."""
    assert not teacher.training and all(not p.requires_grad for p in teacher.parameters())
    scale = initial_feat.square().mean().sqrt().clamp_min(1e-8)
    offsets = torch.zeros_like(initial_feat, requires_grad=True)
    optimizer = torch.optim.Adam([offsets], lr=lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(steps, 1), eta_min=lr * 0.1
    )

    gamma = torch.clamp(hard_scale * confidence, 0.0, 1.0)
    counts = torch.bincount(train_labels.long(), minlength=nclass).float()
    active = (counts > 0).sum().clamp_min(1)
    raw_w = torch.ones(nclass, device=syn_labels.device, dtype=initial_feat.dtype)
    pos = counts > 0
    raw_w[pos] = (1.0 - tail_beta) + tail_beta * (counts.sum() / (active * counts[pos]))
    raw_w = raw_w.clamp(0.5, 4.0)
    node_weights = raw_w[syn_labels]
    node_weights = node_weights / node_weights.mean().clamp_min(1e-8)

    for _ in range(steps):
        optimizer.zero_grad()
        projected = poly @ (initial_feat + scale * offsets)
        _, logits = teacher(projected, mode="e")
        kl = F.kl_div(F.log_softmax(logits / tau, dim=-1), p_bar, reduction="none").sum(dim=-1)
        ce = F.cross_entropy(logits, syn_labels, reduction="none")
        loss = ((1.0 - gamma) * (tau ** 2) * kl + gamma * node_weights * ce).mean()
        loss = loss + lambda_anc * offsets.square().mean()
        loss.backward()
        if audit:
            assert torch.isfinite(loss), "Non-finite PA-FTR loss"
            assert offsets.grad is not None and torch.isfinite(offsets.grad).all()
            assert offsets.grad.abs().max() > 0, "Zero PA-FTR gradient"
            assert all(p.grad is None for p in teacher.parameters())
        optimizer.step()
        scheduler.step()

    return initial_feat + scale * offsets.detach()


def run_baseline_caar_b(cfg: dict, feat_syn: torch.Tensor, label_syn: torch.Tensor,
                        compressed_graph_list: list[torch.Tensor],
                        target_train: torch.Tensor, labels_train: torch.Tensor,
                        target_val: torch.Tensor, labels_val: torch.Tensor,
                        target_all: torch.Tensor, idx_train, idx_val, raw_labels: torch.Tensor,
                        postep: int, device: str = DEVICE) -> torch.Tensor:
    """Arm-B accelerated CAAR baseline (view polynomial precompute + interval-5 validation)."""
    inductive = cfg["inductive"]
    nclass = cfg["classes"]
    alpha = cfg["alpha"]
    frcoe = cfg["frcoe"]
    csttemp = cfg["csttemp"]
    steps = cfg["postprop_num"]
    coe1 = cfg["predcoe"]

    feat_syn_refine = nn.Parameter(torch.zeros_like(feat_syn))
    if inductive:
        reweighted_list = [nn.Parameter(torch.ones(feat_syn.shape[0], feat_syn.shape[0], device=device))
                           for _ in compressed_graph_list]
        matrices = _weighted_polynomial(compressed_graph_list, reweighted_list, steps, alpha)
        model = MLP_Induct(
            nfeat=feat_syn.shape[-1], nhid=cfg["hidden"], dropout=cfg["predropout"],
            weight_decay=cfg["prewd"], nlayers=cfg["prenlayers"], lr=cfg["prelr"],
            with_relu=False, with_bn=False, nclass=nclass, device=device,
        ).to(device)
        opt_rwm = torch.optim.Adam(reweighted_list, lr=cfg["postlr_adj"], weight_decay=cfg["postwd_adj"])
    else:
        matrices = multi_view_polynomials(compressed_graph_list, steps, alpha)
        model = MLP(
            nfeat=feat_syn.shape[-1], nhid=cfg["hidden"], dropout=cfg["predropout"],
            weight_decay=cfg["prewd"], nlayers=cfg["prenlayers"], lr=cfg["prelr"],
            with_relu=False, with_bn=False, nclass=nclass, device=device,
        ).to(device)
        opt_rwm = None

    target_feat_syn_list = (matrices @ (feat_syn + frcoe * feat_syn_refine)).unbind(0)
    opt_feat = torch.optim.Adam([feat_syn_refine], lr=cfg["postlr_feat"], weight_decay=cfg["postwd_feat"])
    opt_model = torch.optim.Adam(model.parameters(), lr=cfg["postlr_model"], weight_decay=cfg["postwd_model"])

    best_acc_val = -1.0
    best_refine = feat_syn_refine.detach().clone()

    for i in range(postep):
        if i == postep // 2:
            opt_feat = torch.optim.Adam([feat_syn_refine], lr=cfg["postlr_feat"] * 0.1, weight_decay=cfg["postwd_feat"])
            opt_model = torch.optim.Adam(model.parameters(), lr=cfg["postlr_model"] * 0.1, weight_decay=cfg["postwd_model"])
            if inductive:
                opt_rwm = torch.optim.Adam(reweighted_list, lr=cfg["postlr_adj"] * 0.1, weight_decay=cfg["postwd_adj"])

        model.train()
        opt_feat.zero_grad()
        opt_model.zero_grad()
        if opt_rwm is not None:
            opt_rwm.zero_grad()

        if inductive:
            pred_real = model(target_train)
            loss_train = F.nll_loss(pred_real, labels_train)
        else:
            pred_real = model(target_all)
            loss_train = F.nll_loss(pred_real[idx_train], raw_labels[idx_train])

        syn_preds = [model(tfs) for tfs in target_feat_syn_list]
        for sp in syn_preds:
            loss_train = loss_train + coe1 * F.nll_loss(sp, label_syn)

        loss_cst = _consistency_loss(syn_preds, temp=csttemp)
        loss_all = cfg["w1"] * loss_cst + cfg["w2"] * loss_train
        loss_all.backward(retain_graph=True)
        opt_model.step()
        opt_feat.step()
        if opt_rwm is not None:
            opt_rwm.step()

        model.eval()
        if not validate_now(i + 1, postep):
            continue
        with torch.no_grad():
            if inductive:
                out_val = model(target_val)
                acc_val = float((out_val.argmax(1) == labels_val).float().mean().item())
            else:
                out_val = model(target_all)
                acc_val = float((out_val[idx_val].argmax(1) == raw_labels[idx_val]).float().mean().item())
            if acc_val > best_acc_val:
                best_acc_val = acc_val
                best_refine = feat_syn_refine.detach().clone()

    return feat_syn + frcoe * best_refine
