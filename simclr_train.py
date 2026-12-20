"""Prototype 1 (historic): SimCLR on CIFAR-10, built on the Lightly library.

Pipeline:  self-supervised pre-training (labels hidden)
        -> freeze backbone
        -> linear probe on test set (top-1)
        -> t-SNE + logs (time, batch size, peak GPU memory)

Run (real experiment, 3 seeds):
    python simclr_train.py --epochs 100 --batch-size 256 --seeds 0 1 2 --out-dir results/simclr

Quick code check without downloading CIFAR:
    python simclr_train.py --fake --epochs 1 --batch-size 64 --seeds 0 --out-dir results/smoke
"""
import argparse
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torchvision
from lightly.loss import NTXentLoss
from lightly.models.modules import SimCLRProjectionHead
from lightly.transforms import SimCLRTransform

import common


class SimCLR(nn.Module):
    def __init__(self):
        super().__init__()
        # ResNet-18 adapted to 32x32 images: 3x3 stem, no max-pool
        r = torchvision.models.resnet18(weights=None)
        r.conv1 = nn.Conv2d(3, 64, 3, 1, 1, bias=False)
        r.maxpool = nn.Identity()
        r.fc = nn.Identity()
        self.backbone = r                                   # outputs 512-d features
        self.projection_head = SimCLRProjectionHead(512, 512, 128)  # 2 layers

    def forward(self, x):
        return self.projection_head(self.backbone(x))


def make_train_loader(args):
    # Hand-crafted augmentations: random resized crop, flip, colour jitter, greyscale.
    tf = SimCLRTransform(input_size=32, gaussian_blur=0.0, cj_strength=0.5,
                         min_scale=0.2, normalize={"mean": list(common.CIFAR_MEAN),
                                                   "std": list(common.CIFAR_STD)})
    if args.fake:
        ds = torchvision.datasets.FakeData(args.fake_size, (3, 32, 32), 10, tf)
    else:
        ds = torchvision.datasets.CIFAR10(args.data_dir, train=True, download=True, transform=tf)
    return torch.utils.data.DataLoader(ds, batch_size=args.batch_size, shuffle=True,
                                       drop_last=True, num_workers=args.workers,
                                       pin_memory=torch.cuda.is_available())


def run_seed(seed, args, device):
    common.set_seed(seed)
    loader = make_train_loader(args)
    model = SimCLR().to(device)
    criterion = NTXentLoss(temperature=0.5)   # every other image in the batch is a negative
    lr = 0.06 * args.batch_size / 256
    opt = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9, weight_decay=5e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    scaler = torch.amp.GradScaler(enabled=(device.type == "cuda"))

    epoch_log = []
    with common.RunLogger() as log:
        for epoch in range(args.epochs):
            model.train()
            t0, total, nb = time.time(), 0.0, 0
            for views, _ in loader:
                x0, x1 = views[0].to(device, non_blocking=True), views[1].to(device, non_blocking=True)
                with torch.autocast(device_type=device.type, enabled=(device.type == "cuda")):
                    loss = criterion(model(x0), model(x1))
                opt.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
                total += loss.item(); nb += 1
            sched.step()
            epoch_log.append({"epoch": epoch + 1, "loss": total / nb, "seconds": time.time() - t0})
            print(f"[seed {seed}] epoch {epoch + 1}/{args.epochs} "
                  f"loss {total / nb:.4f}  {time.time() - t0:.1f}s", flush=True)

    # ---- evaluation: frozen backbone, plain (un-augmented) images ----
    train_plain, test_plain = common.get_cifar10(args.data_dir, args.fake, args.fake_size)
    ftr, ytr = common.extract_features(model.backbone, train_plain, device, num_workers=args.workers)
    fte, yte = common.extract_features(model.backbone, test_plain, device, num_workers=args.workers)
    acc = common.linear_probe(ftr, ytr, fte, yte, seed=seed, device=device,
                              epochs=args.probe_epochs)
    stats = common.embedding_stats(fte)
    print(f"[seed {seed}] linear-probe top-1: {acc:.2f}%  pretrain {log.hours:.3f} h  "
          f"peak GPU {log.peak_gpu_gb:.2f} GB", flush=True)

    os.makedirs(args.out_dir, exist_ok=True)
    if seed == args.seeds[0]:   # one t-SNE (first seed) is enough for Figure 3
        common.plot_tsne(fte, yte, os.path.join(args.out_dir, "tsne_simclr.png"),
                         title=f"SimCLR (2020), probe {acc:.1f}%")
        torch.save(fte, os.path.join(args.out_dir, "test_feats_simclr.pt"))
        torch.save(yte, os.path.join(args.out_dir, "test_labels.pt"))
    torch.save(model.state_dict(), os.path.join(args.out_dir, f"simclr_seed{seed}.pt"))

    stats.pop("std_per_dim")
    res = {"method": "SimCLR", "seed": seed, "probe_top1": acc,
           "pretrain_hours": log.hours, "batch_size": args.batch_size,
           "epochs": args.epochs, "peak_gpu_gb": log.peak_gpu_gb,
           "negatives": True, **stats, "epoch_log": epoch_log}
    common.save_json(res, os.path.join(args.out_dir, f"result_seed{seed}.json"))
    return res


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--data-dir", default="./data")
    p.add_argument("--out-dir", default="results/simclr")
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--probe-epochs", type=int, default=100)
    p.add_argument("--fake", action="store_true", help="random images, code check only")
    p.add_argument("--fake-size", type=int, default=512)
    args = p.parse_args()

    device = common.get_device()
    print("device:", device)
    results = [run_seed(s, args, device) for s in args.seeds]

    # ---- summary row for Table 4 ----
    def ms(key):
        v = np.array([r[key] for r in results]); return v.mean(), v.std()
    acc_m, acc_s = ms("probe_top1")
    summary = {"method": "SimCLR (2020)", "probe_top1_mean": acc_m, "probe_top1_std": acc_s,
               "pretrain_hours_mean": ms("pretrain_hours")[0], "batch_size": args.batch_size,
               "peak_gpu_gb_max": max(r["peak_gpu_gb"] for r in results),
               "negatives": "Yes", "seeds": args.seeds, "epochs": args.epochs}
    common.save_json(summary, os.path.join(args.out_dir, "summary.json"))
    print("\n=== TABLE 4 ROW ===")
    print(f"SimCLR (2020) | {acc_m:.2f} ± {acc_s:.2f} | {summary['pretrain_hours_mean']:.2f} h | "
          f"{args.batch_size} | {summary['peak_gpu_gb_max']:.2f} GB | Yes")


if __name__ == "__main__":
    main()
