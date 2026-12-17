"""Class-balanced clustering and sparse graph coarsening for FastClustGDD."""

import math

import numpy as np
from sklearn.cluster import KMeans, MiniBatchKMeans
import torch

LARGE_DATASETS = {"ogbn-arxiv", "reddit", "ogbn-products"}


def default_method(dataset: str) -> str:
    return "minibatch_kmeans" if dataset in LARGE_DATASETS else "kmeans"


def cluster_means(H: np.ndarray, labels: np.ndarray, n: int) -> np.ndarray:
    sizes = np.bincount(labels, minlength=n).astype(np.float64)
    sums = np.zeros((n, H.shape[1]), dtype=np.float64)
    np.add.at(sums, labels, H)
    return (sums / np.maximum(sizes, 1)[:, None]).astype(np.float32)


def ensure_nonempty(H: np.ndarray, labels: np.ndarray, n: int) -> np.ndarray:
    labels = labels.copy()
    for _ in range(n):
        sizes = np.bincount(labels, minlength=n)
        empty = np.flatnonzero(sizes == 0)
        if empty.size == 0:
            break
        big = sizes.argmax()
        members = np.flatnonzero(labels == big)
        centre = H[members].mean(0)
        far = members[np.argmax(((H[members] - centre) ** 2).sum(1))]
        labels[far] = empty[0]
    return labels


def _sq_dists(H_t: torch.Tensor, C_t: torch.Tensor) -> torch.Tensor:
    return ((H_t ** 2).sum(1, keepdim=True) - 2 * H_t @ C_t.T + (C_t ** 2).sum(1)).clamp_min_(0)


def _capacity_assign(D: np.ndarray, cap: int) -> np.ndarray:
    N, n = D.shape
    best = D.argmin(1)
    two = np.partition(D, 1, axis=1)[:, :2] if n > 1 else np.zeros((N, 2), D.dtype)
    order = np.argsort(-(two[:, 1] - two[:, 0]), kind="stable")
    labels = np.empty(N, dtype=np.int64)
    counts = np.zeros(n, dtype=np.int64)
    full = np.zeros(n, dtype=bool)
    for i in order:
        j = best[i]
        if full[j]:
            row = np.where(full, np.inf, D[i])
            j = int(row.argmin())
        labels[i] = j
        counts[j] += 1
        if counts[j] >= cap:
            full[j] = True
    return labels


def balanced_kmeans(H: np.ndarray, n: int, init_labels: np.ndarray, eps: float = 0.0,
                    max_iter: int = 30, device: str = "cuda:0"):
    N = H.shape[0]
    cap = max(math.ceil((1.0 + eps) * N / n), math.ceil(N / n))
    H_t = torch.as_tensor(H, dtype=torch.float32, device=device)
    centers = cluster_means(H, init_labels, n)
    best_labels, best_wcss, it_used = None, np.inf, 0
    labels = None
    for it in range(max_iter):
        D = _sq_dists(H_t, torch.as_tensor(centers, device=device)).cpu().numpy()
        new = _capacity_assign(D, cap)
        it_used = it + 1
        if labels is not None and np.array_equal(new, labels):
            break
        labels = new
        centers = cluster_means(H, labels, n)
        wcss = ((H - centers[labels]) ** 2).sum()
        if wcss < best_wcss:
            best_wcss, best_labels = wcss, labels.copy()
    return best_labels, {"balance_cap": cap, "balance_iters_used": it_used}


def allocate_clusters(class_sizes: np.ndarray, n: int) -> np.ndarray:
    class_sizes = np.asarray(class_sizes, dtype=np.int64)
    present = np.flatnonzero(class_sizes > 0)
    alloc = np.zeros_like(class_sizes)
    if n >= present.size:
        alloc[present] = 1
    quota = class_sizes / class_sizes.sum() * n
    while alloc.sum() < n:
        room = alloc < class_sizes
        gap = np.where(room, quota - alloc, -np.inf)
        alloc[int(gap.argmax())] += 1
    return alloc


def _base_kmeans(H: np.ndarray, n: int, method: str, seed: int, minibatch: int) -> np.ndarray:
    if method == "minibatch_kmeans":
        return MiniBatchKMeans(n_clusters=n, n_init=3, random_state=seed, batch_size=minibatch).fit(H).labels_
    return KMeans(n_clusters=n, n_init=10, random_state=seed).fit(H).labels_


def class_balanced_kmeans(H: np.ndarray, n: int, seed: int, dataset: str,
                          minibatch: int = 1000, eps: float = 0.0,
                          max_iter: int = 30, device: str = "cuda:0"):
    """Partition nodes into n class-pure, size-balanced clusters."""
    H = np.ascontiguousarray(H, dtype=np.float32)
    pred = H.argmax(1)
    K = H.shape[1]
    alloc = allocate_clusters(np.bincount(pred, minlength=K), n)
    labels = np.empty(H.shape[0], dtype=np.int64)
    offset = 0
    base_method = default_method(dataset)
    for c in np.flatnonzero(alloc):
        idx = np.flatnonzero(pred == c)
        k = int(alloc[c])
        if k == 1:
            sub = np.zeros(idx.size, dtype=np.int64)
        elif k == idx.size:
            sub = np.arange(k, dtype=np.int64)
        else:
            init = _base_kmeans(H[idx], k, base_method, seed, minibatch)
            init = ensure_nonempty(H[idx], init, k)
            sub, _ = balanced_kmeans(H[idx], k, init, eps=eps, max_iter=max_iter, device=device)
        labels[idx] = sub + offset
        offset += k

    labels = np.asarray(labels, dtype=np.int64)
    if (np.bincount(labels, minlength=n) == 0).any():
        labels = ensure_nonempty(H, labels, n)
    centers = cluster_means(H, labels, n)
    return labels, centers


def gpu_class_kmeans(H_gpu: torch.Tensor, n: int, seed: int, max_iter: int = 8,
                   sinkhorn_iters: int = 20, balance_iters: int = 6):
    """Vectorized GPU class-pure K-Means++ followed by log-space Sinkhorn-OT balanced assignment."""
    device = H_gpu.device
    N, C = H_gpu.shape
    pred = H_gpu.argmax(dim=1)
    class_counts = torch.bincount(pred, minlength=C).cpu().numpy()
    alloc = allocate_clusters(class_counts, n)

    labels = torch.empty(N, dtype=torch.long, device=device)
    gen = torch.Generator(device=device).manual_seed(seed)
    offset = 0

    for c in np.flatnonzero(alloc):
        idx = torch.where(pred == int(c))[0]
        k = int(alloc[c])
        M = idx.numel()
        if k == 1:
            sub = torch.zeros(M, dtype=torch.long, device=device)
        elif k >= M:
            sub = torch.arange(M, dtype=torch.long, device=device)[:k]
        else:
            H_c = H_gpu[idx]
            pool = H_c
            if M > 4096:
                perm = torch.randperm(M, generator=gen, device=device)[:4096]
                pool = H_c[perm]
            P = pool.shape[0]
            first = int(torch.randint(0, P, (1,), generator=gen, device=device).item())
            centers = [pool[first]]
            min_d2 = ((pool - centers[0]).square()).sum(dim=1)
            for _ in range(1, k):
                probs = min_d2.clamp_min(1e-12)
                nxt = int(torch.multinomial(probs, 1, generator=gen).item())
                c_vec = pool[nxt]
                centers.append(c_vec)
                d2 = ((pool - c_vec).square()).sum(dim=1)
                min_d2 = torch.minimum(min_d2, d2)
            centers_t = torch.stack(centers, dim=0)

            def _update_centers(assign_vec, dists_mat):
                c_sums = torch.zeros((k, C), dtype=H_c.dtype, device=device)
                c_sums.index_add_(0, assign_vec, H_c)
                c_cnt = torch.bincount(assign_vec, minlength=k)
                empty = torch.where(c_cnt == 0)[0]
                if empty.numel() > 0:
                    assigned_d = dists_mat.gather(1, assign_vec.unsqueeze(1)).squeeze(1)
                    far_idx = torch.topk(assigned_d, k=min(empty.numel(), M)).indices
                    for ei, fi in zip(empty.tolist(), far_idx.tolist()):
                        assign_vec[fi] = ei
                    c_sums.zero_()
                    c_sums.index_add_(0, assign_vec, H_c)
                    c_cnt = torch.bincount(assign_vec, minlength=k)
                return assign_vec, c_sums / c_cnt.clamp_min(1).float().unsqueeze(1)

            # Warm-up standard Lloyd iterations
            sub = None
            for _ in range(max_iter):
                dists = torch.cdist(H_c, centers_t)
                new_sub = dists.argmin(dim=1)
                if sub is not None and torch.equal(new_sub, sub):
                    break
                sub, centers_t = _update_centers(new_sub, dists)

            # Log-space Sinkhorn-OT capacity-balanced Lloyd iterations
            target_log_col = math.log(M / k)
            for _ in range(balance_iters):
                D2 = torch.cdist(H_c, centers_t).square()
                eps = max(0.05 * float(D2.mean().item()), 1e-6)
                K = -D2 / eps
                v = torch.zeros((1, k), dtype=K.dtype, device=device)
                for _ in range(sinkhorn_iters):
                    u = -torch.logsumexp(K + v, dim=1, keepdim=True)
                    v = target_log_col - torch.logsumexp(K + u, dim=0, keepdim=True)
                new_sub = (K + u + v).argmax(dim=1)
                sub, centers_t = _update_centers(new_sub, D2)

        labels[idx] = sub + offset
        offset += k

    g_sums = torch.zeros((n, C), dtype=torch.float32, device=device)
    g_sums.index_add_(0, labels, H_gpu.float())
    g_cnt = torch.bincount(labels, minlength=n).float().clamp_min(1.0)
    centers_np = (g_sums / g_cnt.unsqueeze(1)).cpu().numpy()
    return labels, centers_np


def coarsen_adjacency(cluster_labels: torch.Tensor, adj_norm: torch.Tensor, n_syn: int) -> torch.Tensor:
    """Compute single coarsened adjacency C^T @ adj_norm @ C with zero diagonal."""
    n_nodes = cluster_labels.shape[0]
    counts = torch.bincount(cluster_labels, minlength=n_syn).float().clamp_min(1.0)
    C = torch.zeros((n_nodes, n_syn), dtype=torch.float32, device=adj_norm.device)
    C.scatter_(1, cluster_labels.long().unsqueeze(1), (1.0 / counts[cluster_labels]).unsqueeze(1))
    adj_syn = C.t() @ torch.sparse.mm(adj_norm, C)
    adj_syn.fill_diagonal_(0.0)
    return adj_syn


def build_initial_synthetic(target_feat: torch.Tensor, cluster_labels: torch.Tensor,
                            cluster_centers: np.ndarray, n_syn: int, device: str):
    """Aggregate cluster mean features and majority/center labels."""
    feat_list = []
    for k in range(n_syn):
        idx = torch.where(cluster_labels == k)[0]
        feat_list.append(target_feat[idx].mean(dim=0))
    feat_syn = torch.stack(feat_list, dim=0)
    centers_t = torch.as_tensor(cluster_centers, dtype=torch.float32, device=device)
    labels_syn = torch.argmax(centers_t, dim=-1).long()
    return feat_syn, labels_syn
