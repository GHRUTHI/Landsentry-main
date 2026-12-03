"""
LandSentry v2 training.

Every run writes runs/<run_name>/ containing:
    config.json   - all arguments + software versions + data channel labels
    log.csv       - per-epoch train loss, val loss, val precision/recall/F1/IoU
    best.pt       - checkpoint with model weights, config, normalisation stats,
                    and the decision threshold tuned on validation

Examples
    # within-event (Kodagu spatial blocks)
    python train.py --model siamese --train data/ml_v2/kodagu/train \
        --val data/ml_v2/kodagu/validation --run_name siam_kodagu_s0 --seed 0

    # leave-one-event-out: train on Kerala+Kodagu, Wayanad is evaluated later
    python train.py --model siamese \
        --train data/ml_v2/kerala2018/train data/ml_v2/kodagu/train \
        --val data/ml_v2/kerala2018/validation data/ml_v2/kodagu/validation \
        --run_name loeo_wayanad_siam_s0 --seed 0

    # contribution C2: positive-unlabelled loss
    python train.py ... --loss nnpu --pu_completeness 0.7
"""
import argparse
import csv
import json
import os
import platform
import random
import time

import numpy as np
import torch
from torch.utils.data import DataLoader, WeightedRandomSampler

from data.dataset_v2 import LandslideDatasetV2
from models.losses import build_loss_v2
from models.siamese_cnn import SiameseChangeDetector
from models.transformer_cd import TransformerChangeDetector
from utils.metrics_v2 import best_threshold, counts, scores


def build_model(name, in_channels):
    if name == "siamese":
        return SiameseChangeDetector(in_channels=in_channels)
    if name == "transformer":
        return TransformerChangeDetector(in_channels=in_channels)
    raise ValueError(name)


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def worker_init(wid):
    s = torch.initial_seed() % 2**32
    np.random.seed(s + wid)
    random.seed(s + wid)


@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    probs, masks = [], []
    for pre, post, target, valid in loader:
        p = torch.sigmoid(model(pre.to(device), post.to(device))).cpu().numpy()[:, 0]
        m = target.numpy()[:, 0].astype(np.uint8)
        m[valid.numpy()[:, 0] == 0] = 255
        probs.append(p)
        masks.append(m)
    return np.concatenate(probs), np.concatenate(masks)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["siamese", "transformer"], required=True)
    ap.add_argument("--train", nargs="+", required=True, help="one or more split dirs")
    ap.add_argument("--val", nargs="+", required=True)
    ap.add_argument("--run_name", required=True)
    ap.add_argument("--runs_dir", default="runs")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--patience", type=int, default=20)
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--weight_decay", type=float, default=1e-4)
    ap.add_argument("--no_ndvi", action="store_true")
    ap.add_argument("--no_augment", action="store_true")
    ap.add_argument("--loss", choices=["bce_dice", "nnpu"], default="bce_dice")
    ap.add_argument("--pos_weight", type=float, default=None,
                    help="BCE positive weight; default = sqrt(neg/pos) of the training set")
    ap.add_argument("--pu_prior", type=float, default=None, help="nnPU class prior (true landslide fraction)")
    ap.add_argument("--pu_completeness", type=float, default=0.7,
                    help="if --pu_prior is unset: prior = labelled fraction / completeness")
    ap.add_argument("--num_workers", type=int, default=2)
    ap.add_argument("--no_balance", action="store_true",
                    help="disable balanced sampling (default: half the samples contain landslides)")
    ap.add_argument("--samples_per_epoch", type=int, default=0, help="0 = number of training patches")
    ap.add_argument("--label_drop", type=float, default=0.0,
                    help="fraction of TRAINING landslide objects hidden (incomplete-inventory test)")
    args = ap.parse_args()

    seed_everything(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    run_dir = os.path.join(args.runs_dir, args.run_name)
    os.makedirs(run_dir, exist_ok=True)

    use_ndvi = not args.no_ndvi
    train_ds = LandslideDatasetV2(args.train, use_ndvi=use_ndvi, augment=not args.no_augment,
                                  label_drop=args.label_drop, drop_seed=args.seed)
    if args.label_drop > 0:
        print(f'label_drop: hid {train_ds.dropped[0]} of {train_ds.dropped[1]} training landslide objects')
    val_ds = LandslideDatasetV2(args.val, stats=train_ds.stats, use_ndvi=use_ndvi)
    if val_ds.channel_labels != train_ds.channel_labels:
        raise SystemExit("train/val channels differ")

    g = torch.Generator().manual_seed(args.seed)
    has_pos = (train_ds.masks == 1).reshape(len(train_ds), -1).any(1)
    n_epoch = args.samples_per_epoch or len(train_ds)
    if not args.no_balance and 0 < has_pos.sum() < len(has_pos):
        w = np.where(has_pos, 0.5 / has_pos.sum(), 0.5 / (~has_pos).sum())
        sampler = WeightedRandomSampler(torch.as_tensor(w, dtype=torch.double), n_epoch, replacement=True, generator=g)
        train_loader = DataLoader(train_ds, batch_size=args.batch_size, sampler=sampler,
                                  num_workers=args.num_workers, worker_init_fn=worker_init)
    else:
        train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, generator=g,
                                  num_workers=args.num_workers, worker_init_fn=worker_init, drop_last=False)
    print(f"patches with landslides: {int(has_pos.sum())} of {len(has_pos)}; balanced sampling: "
          f"{not args.no_balance}; samples per epoch: {n_epoch}")
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)

    pf = train_ds.positive_fraction()
    pos_weight = args.pos_weight if args.pos_weight is not None else float(np.sqrt((1 - pf) / max(pf, 1e-6)))
    pu_prior = args.pu_prior if args.pu_prior is not None else min(pf / args.pu_completeness, 0.5)
    criterion = build_loss_v2(args.loss, pos_weight=torch.tensor([pos_weight], device=device), pu_prior=pu_prior)

    model = build_model(args.model, train_ds.in_channels).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)

    cfg = vars(args) | {
        "in_channels": train_ds.in_channels, "channel_labels": train_ds.channel_labels,
        "train_patches": len(train_ds), "val_patches": len(val_ds),
        "train_positive_fraction": pf, "dropped_objects": list(train_ds.dropped), "pos_weight_used": pos_weight,
        "pu_prior_used": pu_prior if args.loss == "nnpu" else None, "n_params": n_params,
        "torch": torch.__version__, "python": platform.python_version(), "device": str(device),
        "started": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    with open(os.path.join(run_dir, "config.json"), "w") as f:
        json.dump(cfg, f, indent=2)
    print(f"[{args.run_name}] train={len(train_ds)} val={len(val_ds)} ch={train_ds.channel_labels} "
          f"pos_frac={pf:.4f} params={n_params/1e6:.2f}M device={device}")

    log_f = open(os.path.join(run_dir, "log.csv"), "w", newline="")
    log = csv.writer(log_f)
    log.writerow(["epoch", "train_loss", "val_loss", "val_precision", "val_recall", "val_f1", "val_iou", "lr"])

    best_f1, best_epoch, bad = -1.0, 0, 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        tot, n = 0.0, 0
        for pre, post, target, valid in train_loader:
            pre, post, target, valid = pre.to(device), post.to(device), target.to(device), valid.to(device)
            loss = criterion(model(pre, post), target, valid)
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += loss.item() * pre.size(0)
            n += pre.size(0)
        sched.step()

        # validation: loss + metrics accumulated over ALL valid pixels (not per batch)
        model.eval()
        vtot, vn = 0.0, 0
        with torch.no_grad():
            for pre, post, target, valid in val_loader:
                pre, post, target, valid = pre.to(device), post.to(device), target.to(device), valid.to(device)
                vtot += criterion(model(pre, post), target, valid).item() * pre.size(0)
                vn += pre.size(0)
        probs, masks = predict(model, val_loader, device)
        m = scores(*counts(probs, masks, 0.5))
        lr = opt.param_groups[0]["lr"]
        log.writerow([epoch, tot / n, vtot / vn, m["precision"], m["recall"], m["f1"], m["iou"], lr])
        log_f.flush()
        print(f"ep {epoch:3d} loss {tot/n:.4f} vloss {vtot/vn:.4f} vF1 {m['f1']:.4f} "
              f"vP {m['precision']:.3f} vR {m['recall']:.3f}")

        if m["f1"] > best_f1:
            best_f1, best_epoch, bad = m["f1"], epoch, 0
            torch.save({"model_state": model.state_dict(), "config": cfg, "stats": train_ds.stats,
                        "epoch": epoch, "val_f1_at_0.5": m["f1"]}, os.path.join(run_dir, "best.pt"))
        else:
            bad += 1
            if bad >= args.patience:
                print(f"early stop at epoch {epoch} (best {best_epoch})")
                break
    log_f.close()

    # tune the decision threshold on validation with the best weights, then freeze it
    ckpt = torch.load(os.path.join(run_dir, "best.pt"), map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state"])
    probs, masks = predict(model, val_loader, device)
    thr = best_threshold(probs, masks)
    ckpt["threshold"] = thr
    ckpt["val_metrics_at_threshold"] = scores(*counts(probs, masks, thr))
    torch.save(ckpt, os.path.join(run_dir, "best.pt"))
    with open(os.path.join(run_dir, "train_summary.json"), "w") as f:
        json.dump({"best_epoch": best_epoch, "threshold": thr,
                   "val_at_0.5": scores(*counts(probs, masks, 0.5)),
                   "val_at_threshold": ckpt["val_metrics_at_threshold"]}, f, indent=2)
    print(f"best epoch {best_epoch}; val-tuned threshold {thr}; val F1 {ckpt['val_metrics_at_threshold']['f1']:.4f}")


if __name__ == "__main__":
    main()
