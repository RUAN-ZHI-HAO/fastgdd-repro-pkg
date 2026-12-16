"""Downstream GCN training with Identity Shortcut and optional soft-target distillation."""

from copy import deepcopy
import time

import torch
import torch.nn.functional as F

from models.gcn import GCN, GraphConvolution
from protocol import DEVICE, seed_everything, validate_now, schedule, utils

_ORIGINAL_GC_FORWARD = GraphConvolution.forward
_BYPASS_ENABLED = False


def enable_identity_bypass() -> None:
    """Bypass sparse identity matrix multiply in GraphConvolution when adj is None."""
    global _BYPASS_ENABLED
    if _BYPASS_ENABLED:
        return

    def with_bypass(self, features, adj):
        if adj is not None:
            return _ORIGINAL_GC_FORWARD(self, features, adj)
        support = torch.mm(features, self.weight)
        return support if self.bias is None else support + self.bias

    GraphConvolution.forward = with_bypass
    _BYPASS_ENABLED = True


def downstream_model(data, cfg: dict, device: str = DEVICE) -> GCN:
    arxiv = cfg.get("dataset") == "ogbn-arxiv" or int(data.nclass) == 40
    return GCN(
        nfeat=data.feat_full.shape[1],
        nhid=cfg["hidden"],
        dropout=0.5,
        weight_decay=0.0 if arxiv else 5e-4,
        nlayers=2,
        with_bn=arxiv,
        nclass=data.nclass,
        device=device,
    ).to(device)


def graph_input(x, adj, device: str = DEVICE):
    x_t, adj_t = utils.to_tensor(x, adj, device=device)
    return x_t, utils.normalize_adj_tensor(adj_t, sparse=True)


def audit_identity_bypass(data, cfg: dict, feat_syn: torch.Tensor, n_syn: int,
                          device: str = DEVICE) -> tuple[float, float]:
    """Verify Identity Shortcut (adj=None) matches sparse identity CSR forward & backward."""
    enable_identity_bypass()
    identity_csr = torch.eye(n_syn, device=device).to_sparse_csr()

    def run(adj):
        seed_everything(2026)
        model = downstream_model(data, cfg, device=device)
        model.initialize()
        model.multi_label = False
        x = feat_syn.detach().clone().requires_grad_()
        out = model(x, adj)
        out.square().mean().backward()
        return out.detach(), [x.grad, *(p.grad for p in model.parameters())]

    out_csr, grad_csr = run(identity_csr)
    out_skip, grad_skip = run(None)
    torch.testing.assert_close(out_skip, out_csr, atol=2e-6, rtol=2e-5)
    for g_csr, g_skip in zip(grad_csr, grad_skip, strict=True):
        torch.testing.assert_close(g_skip, g_csr, atol=2e-6, rtol=2e-5)

    out_delta = float((out_skip - out_csr).abs().max().item())
    grad_delta = max(float((s - c).abs().max().item()) for c, s in zip(grad_csr, grad_skip))
    return out_delta, grad_delta


def fit_downstream(data, cfg: dict, feat_syn: torch.Tensor, adj_syn,
                   labels_syn: torch.Tensor, val_graph: tuple,
                   val_y: torch.Tensor, val_idx, seed: int, iters: int = 600,
                   soft_targets: torch.Tensor | None = None,
                   soft_alpha: float = 0.0, soft_tau: float = 1.5,
                   device: str = DEVICE):
    """Train downstream GCN on condensed graph with cadence-5 validation."""
    enable_identity_bypass()
    seed_everything(seed)
    model = downstream_model(data, cfg, device=device)
    model.initialize()
    model.multi_label = False
    optimizer = torch.optim.Adam(model.parameters(), lr=model.lr, weight_decay=model.weight_decay)

    best = -1.0
    state = deepcopy(model.state_dict())
    checkpoints, events = [], []
    feat_detached = feat_syn.detach()
    adj_input = None if adj_syn is None else adj_syn.detach()

    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()

    for epoch in range(iters):
        if epoch == iters // 2:
            optimizer = torch.optim.Adam(
                model.parameters(), lr=model.lr * 0.1, weight_decay=model.weight_decay
            )
        begin = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        begin.record()

        model.train()
        optimizer.zero_grad()
        log_prob = model(feat_detached, adj_input)
        loss = F.nll_loss(log_prob, labels_syn)
        if soft_targets is not None and soft_alpha > 0.0:
            # log_softmax is shift-invariant, so log_softmax(log_prob / T) == log_softmax(logits / T).
            kl = F.kl_div(
                F.log_softmax(log_prob / soft_tau, dim=-1),
                soft_targets,
                reduction="batchmean",
            )
            loss = (1.0 - soft_alpha) * loss + soft_alpha * (soft_tau ** 2) * kl
        loss.backward()
        optimizer.step()

        end.record()
        events.append((begin, end))

        model.eval()
        if validate_now(epoch + 1, iters):
            checkpoints.append(epoch + 1)
            with torch.no_grad():
                pred = model(*val_graph)
                pred = pred if val_idx is None else pred[val_idx]
                acc = float((pred.argmax(1) == val_y).double().mean().item())
                if acc > best:
                    best = acc
                    state = deepcopy(model.state_dict())

    torch.cuda.synchronize()
    fit_s = time.perf_counter() - start
    peak = torch.cuda.max_memory_allocated()
    assert checkpoints == schedule(iters)
    gpu_s = sum(b.elapsed_time(e) for b, e in events) / 1000.0
    cpu_state = {k: v.cpu() for k, v in state.items()}
    metrics = dict(
        val=best,
        fit_s=fit_s,
        train_gpu_s=gpu_s,
        train_peak_bytes=int(peak),
        validations=len(checkpoints),
    )
    return cpu_state, metrics
