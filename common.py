"""Shared utilities for BOTH prototypes (SimCLR and EB-JEPA).

Harini owns this file; Denuri imports it for the JEPA runs so that the two
methods are scored with exactly the same probe, t-SNE and logging.

Public interface (agree this with Denuri):
    set_seed(seed)
    get_cifar10(data_dir, fake=False, fake_size=512) -> (train_plain, test_plain)
    extract_features(encoder, dataset, device, batch_size=512) -> (feats, labels)
    linear_probe(train_feats, train_labels, test_feats, test_labels, ...) -> top1 (%)
    embedding_stats(feats) -> dict(mean_std, min_std, effective_rank)
    plot_tsne(feats, labels, path, title, n=5000, seed=0)
    RunLogger  (context manager: wall-clock time and peak GPU memory)
    save_json(obj, path)
"""
import json
import math
import random
import time

import numpy as np
import torch
import torch.nn as nn
import torchvision
import torchvision.transforms as T

CIFAR_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR_STD = (0.2470, 0.2435, 0.2616)
CLASSES = ["airplane", "automobile", "bird", "cat", "deer",
           "dog", "frog", "horse", "ship", "truck"]


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def plain_transform():
    """No augmentation: used for feature extraction and probing only."""
    return T.Compose([T.ToTensor(), T.Normalize(CIFAR_MEAN, CIFAR_STD)])


def get_cifar10(data_dir="./data", fake=False, fake_size=512):
    """Returns (train, test) with the plain transform (no augmentation).
    fake=True uses random images, only for a quick code check."""
    tf = plain_transform()
    if fake:
        train = torchvision.datasets.FakeData(fake_size, (3, 32, 32), 10, tf)
        test = torchvision.datasets.FakeData(fake_size // 2, (3, 32, 32), 10, tf)
        return train, test
    train = torchvision.datasets.CIFAR10(data_dir, train=True, download=True, transform=tf)
    test = torchvision.datasets.CIFAR10(data_dir, train=False, download=True, transform=tf)
    return train, test


@torch.no_grad()
def extract_features(encoder, dataset, device, batch_size=512, num_workers=2):
    """Run a FROZEN encoder over a dataset. Returns (features [N,D], labels [N])."""
    encoder.eval().to(device)
    loader = torch.utils.data.DataLoader(dataset, batch_size=batch_size,
                                         shuffle=False, num_workers=num_workers)
    feats, labels = [], []
    for x, y in loader:
        f = encoder(x.to(device, non_blocking=True))
        feats.append(f.flatten(1).float().cpu())
        labels.append(y)
    return torch.cat(feats), torch.cat(labels)


def linear_probe(train_feats, train_labels, test_feats, test_labels,
                 epochs=100, lr=1e-3, weight_decay=1e-5, batch_size=1024,
                 seed=0, device=None):
    """Linear probe: freeze the encoder, train ONE linear layer on its features.
    Returns test top-1 accuracy in percent."""
    device = device or get_device()
    g = torch.Generator().manual_seed(seed)
    mean, std = train_feats.mean(0, keepdim=True), train_feats.std(0, keepdim=True) + 1e-6
    xtr = ((train_feats - mean) / std).to(device)
    xte = ((test_feats - mean) / std).to(device)
    ytr, yte = train_labels.to(device), test_labels.to(device)

    clf = nn.Linear(xtr.shape[1], 10).to(device)
    opt = torch.optim.AdamW(clf.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    n = xtr.shape[0]
    for _ in range(epochs):
        perm = torch.randperm(n, generator=g).to(device)
        for i in range(0, n, batch_size):
            idx = perm[i:i + batch_size]
            loss = nn.functional.cross_entropy(clf(xtr[idx]), ytr[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        sched.step()
    with torch.no_grad():
        acc = (clf(xte).argmax(1) == yte).float().mean().item() * 100
    return acc


def embedding_stats(feats):
    """Collapse diagnostics (also used for Denuri's ablation).
    - std per dimension (near 0 everywhere => collapse)
    - effective rank = exp(entropy of normalised singular values) (near 1 => collapse)"""
    f = feats.float()
    f = f - f.mean(0, keepdim=True)
    std = f.std(0)
    s = torch.linalg.svdvals(f)
    p = s / s.sum().clamp_min(1e-12)
    eff_rank = math.exp(-(p * torch.log(p.clamp_min(1e-12))).sum().item())
    return {"mean_std": std.mean().item(), "min_std": std.min().item(),
            "effective_rank": eff_rank, "std_per_dim": std.tolist()}


def plot_tsne(feats, labels, path, title="t-SNE of test embeddings", n=5000, seed=0):
    """2-D t-SNE of (a subsample of) test-set embeddings, coloured by class."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.manifold import TSNE

    rng = np.random.RandomState(seed)
    idx = rng.choice(len(feats), size=min(n, len(feats)), replace=False)
    x = feats[idx].numpy()
    y = labels[idx].numpy()
    emb = TSNE(n_components=2, init="pca", perplexity=30, random_state=seed).fit_transform(x)
    fig, ax = plt.subplots(figsize=(6, 6))
    sc = ax.scatter(emb[:, 0], emb[:, 1], c=y, cmap="tab10", s=4)
    ax.legend(sc.legend_elements()[0], CLASSES, fontsize=7, loc="best", markerscale=0.8)
    ax.set_title(title)
    ax.set_xticks([]); ax.set_yticks([])
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


class RunLogger:
    """with RunLogger() as log: ...train...   then log.hours, log.peak_gpu_gb"""
    def __enter__(self):
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        self.t0 = time.time()
        return self

    def __exit__(self, *exc):
        self.seconds = time.time() - self.t0
        self.hours = self.seconds / 3600
        self.peak_gpu_gb = (torch.cuda.max_memory_allocated() / 1024 ** 3
                            if torch.cuda.is_available() else 0.0)
        return False


def save_json(obj, path):
    with open(path, "w") as f:
        json.dump(obj, f, indent=2)
