"""Feature propagation, baseline linear teacher, and closed-form Ridge teacher."""

from copy import deepcopy

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.gcn import MLP, MLP_Induct
from protocol import DEVICE


def propagate_features(features: torch.Tensor, adj_norm: torch.Tensor,
                       prop_num: int, alpha: float) -> torch.Tensor:
    """APPNP closed-form feature propagation Z = (1-a) sum_{t=0}^{T-1} a^t A^t X."""
    prop = features
    target = (1.0 - alpha) * prop
    for _ in range(1, prop_num):
        prop = alpha * torch.sparse.mm(adj_norm, prop)
        target = target + (1.0 - alpha) * prop
    return target


class LinearTeacher(nn.Module):
    """Affine classification teacher compatible with upstream MLP(with_relu=False) API."""

    def __init__(self, nfeat: int, nclass: int):
        super().__init__()
        self.with_relu = False
        self.with_bn = False
        self.linear = nn.Linear(nfeat, nclass)

    def forward(self, x: torch.Tensor, mode: str = "t"):
        logits = self.linear(x)
        log_prob = F.log_softmax(logits, dim=-1)
        return (log_prob, logits) if mode == "e" else log_prob


def freeze_teacher(model: nn.Module) -> nn.Module:
    model.eval()
    model.zero_grad(set_to_none=True)
    for p in model.parameters():
        p.requires_grad_(False)
    return model


def train_baseline_teacher(cfg: dict, target_train: torch.Tensor, labels_train: torch.Tensor,
                           target_val: torch.Tensor, labels_val: torch.Tensor,
                           target_all: torch.Tensor, adj_norm: torch.Tensor,
                           idx_train, data, preep: int, device: str = DEVICE):
    """Train upstream MLP / MLP_Induct linear teacher (no test set leakage)."""
    nfeat = target_train.shape[-1]
    nclass = int(data.nclass)
    if cfg["inductive"]:
        model = MLP_Induct(
            nfeat=nfeat,
            nhid=cfg["hidden"],
            dropout=cfg["predropout"],
            weight_decay=cfg["prewd"],
            nlayers=cfg["prenlayers"],
            lr=cfg["prelr"],
            with_relu=False,
            with_bn=False,
            nclass=nclass,
            device=device,
        ).to(device)
        model.fit_with_val(target_train, labels_train, target_val, labels_val, train_iters=preep)
        freeze_teacher(model)
        with torch.no_grad():
            _, logits = model.predict(target_train, mode="e")
        return model, logits

    model = MLP(
        nfeat=nfeat,
        nhid=cfg["hidden"],
        dropout=cfg["predropout"],
        weight_decay=cfg["prewd"],
        nlayers=cfg["prenlayers"],
        lr=cfg["prelr"],
        with_relu=False,
        with_bn=False,
        nclass=nclass,
        device=device,
    ).to(device)
    model.fit_with_val(
        target_all, adj_norm, labels_train, idx_train, data,
        train_iters=preep, normalize=False, verbose=False,
    )
    freeze_teacher(model)
    with torch.no_grad():
        _, logits = model.predict(target_all, mode="e")
    return model, logits


def _solve_ridge_primal(Z_c: torch.Tensor, Y_c: torch.Tensor, lam: float) -> torch.Tensor:
    d = Z_c.shape[1]
    gram = Z_c.t() @ Z_c
    gram.diagonal().add_(lam)
    rhs = Z_c.t() @ Y_c
    return torch.linalg.solve(gram, rhs)


def _solve_ridge_dual(Z_c: torch.Tensor, Y_c: torch.Tensor, lam: float) -> torch.Tensor:
    n = Z_c.shape[0]
    gram = Z_c @ Z_c.t()
    gram.diagonal().add_(lam)
    dual_alpha = torch.linalg.solve(gram, Y_c)
    return Z_c.t() @ dual_alpha


def solve_ridge(Z_train: torch.Tensor, labels_train: torch.Tensor,
                nclass: int, lam: float = 1.0):
    """Closed-form Ridge regression with unpenalized bias via centering (GPU float64)."""
    Z64 = Z_train.to(torch.float64)
    Y64 = F.one_hot(labels_train.long(), num_classes=nclass).to(torch.float64)
    mu_z = Z64.mean(dim=0, keepdim=True)
    mu_y = Y64.mean(dim=0, keepdim=True)
    Z_c = Z64 - mu_z
    Y_c = Y64 - mu_y
    if Z_c.shape[0] >= Z_c.shape[1]:
        W = _solve_ridge_primal(Z_c, Y_c, lam)
    else:
        W = _solve_ridge_dual(Z_c, Y_c, lam)
    b = (mu_y - mu_z @ W).squeeze(0)
    return W.to(torch.float32), b.to(torch.float32)


@torch.no_grad()
def audit_ridge_duality(Z_train: torch.Tensor, labels_train: torch.Tensor,
                        nclass: int, lam: float = 1.0) -> float:
    """Verify primal and dual Ridge solutions agree to numerical precision."""
    # Cap rows to avoid O(N^2) Gram allocation on large graphs (e.g. ogbn-arxiv / reddit).
    if Z_train.shape[0] > 256:
        Z_train = Z_train[:256]
        labels_train = labels_train[:256]
    Z64 = Z_train.to(torch.float64)
    Y64 = F.one_hot(labels_train.long(), num_classes=nclass).to(torch.float64)
    Z_c = Z64 - Z64.mean(dim=0, keepdim=True)
    Y_c = Y64 - Y64.mean(dim=0, keepdim=True)
    W_p = _solve_ridge_primal(Z_c, Y_c, lam)
    W_d = _solve_ridge_dual(Z_c, Y_c, lam)
    return float((W_p - W_d).abs().max().item())


class FactoredLinearTeacher(nn.Module):
    """Two-layer affine MLP matching upstream MLP(with_relu=False, with_bn=False)."""

    def __init__(self, nfeat: int, nhid: int, nclass: int, dropout: float = 0.6):
        super().__init__()
        self.with_relu = False
        self.with_bn = False
        self.dropout = dropout
        self.fc1 = nn.Linear(nfeat, nhid)
        self.fc2 = nn.Linear(nhid, nclass)

    def forward(self, x: torch.Tensor, mode: str = "t"):
        h = self.fc1(x)
        h = F.dropout(h, self.dropout, training=self.training)
        logits = self.fc2(h)
        log_prob = F.log_softmax(logits, dim=-1)
        return (log_prob, logits) if mode == "e" else log_prob


def train_fast_teacher(cfg: dict, Z_train: torch.Tensor, labels_train: torch.Tensor,
                       Z_val: torch.Tensor, labels_val: torch.Tensor,
                       Z_all: torch.Tensor, nclass: int,
                       lam: float = 1.0, fast_steps: int = 200,
                       lr: float = 0.02, device: str = DEVICE):
    """Ridge-SVD warm-started 2-layer affine teacher with training-only fast CE fine-tuning."""
    nfeat = Z_train.shape[1]
    nhid = cfg["hidden"]
    dropout = cfg["predropout"]

    W0, b0 = solve_ridge(Z_train, labels_train, nclass=nclass, lam=lam)
    teacher = FactoredLinearTeacher(nfeat, nhid, nclass, dropout=dropout).to(device)

    with torch.no_grad():
        U, S, Vh = torch.linalg.svd(W0, full_matrices=False)
        rank = min(S.shape[0], nhid)
        sqrt_s = torch.sqrt(S[:rank])
        W1_top = (U[:, :rank] * sqrt_s.unsqueeze(0)).t()
        W2_left = (sqrt_s.unsqueeze(1) * Vh[:rank, :]).t()

        # Extra channels retain small random weights in both layers.
        teacher.fc1.weight.normal_(std=1e-3)
        teacher.fc1.weight[:rank, :].copy_(W1_top)
        teacher.fc1.bias.zero_()
        teacher.fc2.weight.normal_(std=1e-3)
        teacher.fc2.weight[:, :rank].copy_(W2_left)
        teacher.fc2.bias.copy_(b0)

        teacher.eval()
        best_val = float((teacher.fc2(teacher.fc1(Z_val)).argmax(1) == labels_val).float().mean().item())
        best_state = deepcopy(teacher.state_dict())

    opt = torch.optim.Adam(teacher.parameters(), lr=lr, weight_decay=0.0)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=max(fast_steps, 1), eta_min=lr * 0.1
    )

    for step in range(1, fast_steps + 1):
        teacher.train()
        opt.zero_grad()
        loss = F.nll_loss(teacher(Z_train), labels_train)
        loss.backward()
        opt.step()
        scheduler.step()

        if step % 20 == 0 or step == fast_steps:
            teacher.eval()
            with torch.no_grad():
                acc = float((teacher.fc2(teacher.fc1(Z_val)).argmax(1) == labels_val).float().mean().item())
                if acc >= best_val:
                    best_val = acc
                    best_state = deepcopy(teacher.state_dict())

    teacher.load_state_dict(best_state)
    freeze_teacher(teacher)
    with torch.no_grad():
        _, logits = teacher(Z_all, mode="e")
    return teacher, logits
