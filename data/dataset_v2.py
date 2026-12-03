"""
v2 dataset: reads the output of scripts/rebuild_*_dataset.py.

* Channels are identified by NAME from metadata.json, so band order can never
  silently differ between events again.
* Normalisation statistics are computed from the TRAINING arrays of the
  current run and passed explicitly to validation/test datasets (and stored
  in the checkpoint), never borrowed from another event's file.
* Masks keep IGNORE_INDEX (255) for no-data; __getitem__ returns a 0/1
  `valid` tensor so losses and metrics skip those pixels.
"""
import json
import os

import numpy as np

try:  # torch is only needed for the Dataset class; helpers work without it
    import torch
    from torch.utils.data import Dataset
except ImportError:  # pragma: no cover
    torch = None
    Dataset = object

IGNORE_INDEX = 255


def _channels(meta):
    if "channels" in meta:
        return list(meta["channels"])
    bands = meta["bands"]
    return [f"pre_{b}" for b in bands] + [f"post_{b}" for b in bands]


def load_split(split_dir):
    """Return (images [N,C,H,W] float32, masks [N,H,W] uint8, channel names)."""
    meta_path = os.path.join(os.path.dirname(split_dir.rstrip("/\\")), "metadata.json")
    with open(meta_path) as f:
        meta = json.load(f)
    x = np.load(os.path.join(split_dir, "images.npy")).astype(np.float32)
    y = np.load(os.path.join(split_dir, "masks.npy")).astype(np.uint8)
    return x, y, _channels(meta)


def build_inputs(x, names, use_ndvi=True):
    """
    Arrange raw channels into (pre_stack, post_stack) with identical layout.
    Static layers (no 'pre_'/'post_' prefix, e.g. slope) are appended to both.
    NDVI is computed per date from B4/B8 by name.
    """
    pre_idx = [i for i, n in enumerate(names) if n.startswith("pre_")]
    post_idx = [i for i, n in enumerate(names) if n.startswith("post_")]
    pre_b = [names[i][4:] for i in pre_idx]
    post_b = [names[i][5:] for i in post_idx]
    if pre_b != post_b:
        raise ValueError(f"pre/post band mismatch: {pre_b} vs {post_b}")
    static_idx = [i for i, n in enumerate(names) if not n.startswith(("pre_", "post_"))]
    pre, post = x[:, pre_idx], x[:, post_idx]
    labels = list(pre_b)
    if use_ndvi:
        r, n = pre_b.index("B4"), pre_b.index("B8")

        def ndvi(a):
            return ((a[:, n] - a[:, r]) / (a[:, n] + a[:, r] + 1e-6))[:, None]
        pre = np.concatenate([pre, ndvi(pre)], 1)
        post = np.concatenate([post, ndvi(post)], 1)
        labels.append("NDVI")
    if static_idx:
        pre = np.concatenate([pre, x[:, static_idx]], 1)
        post = np.concatenate([post, x[:, static_idx]], 1)
        labels += [names[i] for i in static_idx]
    return pre.astype(np.float32), post.astype(np.float32), labels


def compute_stats(pre, post, masks):
    """Per-channel mean/std over valid pixels of both dates (shared Siamese input)."""
    valid = masks != IGNORE_INDEX
    both = np.concatenate([np.moveaxis(pre, 1, 0)[:, valid], np.moveaxis(post, 1, 0)[:, valid]], 1)
    return {"mean": both.mean(1).tolist(), "std": (both.std(1) + 1e-6).tolist()}


class LandslideDatasetV2(Dataset):
    def __init__(self, split_dirs, stats=None, use_ndvi=True, augment=False,
                 label_drop=0.0, drop_seed=0):
        if isinstance(split_dirs, str):
            split_dirs = [split_dirs]
        pres, posts, masks, labels, src = [], [], [], None, []
        for d in split_dirs:
            x, y, names = load_split(d)
            pre, post, lab = build_inputs(x, names, use_ndvi)
            if labels is not None and lab != labels:
                raise ValueError(f"{d}: channels {lab} differ from {labels}")
            labels = lab
            pres.append(pre); posts.append(post); masks.append(y)
            src += [d] * len(y)
        self.pre = np.concatenate(pres)
        self.post = np.concatenate(posts)
        self.masks = np.concatenate(masks)
        self.dropped = (0, 0)
        if label_drop > 0:
            from scipy import ndimage
            rng = np.random.default_rng(drop_seed)
            n_all = n_drop = 0
            for k in range(len(self.masks)):
                lab, n = ndimage.label(self.masks[k] == 1, np.ones((3, 3)))
                for j in range(1, n + 1):
                    n_all += 1
                    if rng.random() < label_drop:
                        self.masks[k][lab == j] = 0
                        n_drop += 1
            self.dropped = (n_drop, n_all)
        self.channel_labels = labels
        self.source = src
        self.stats = stats or compute_stats(self.pre, self.post, self.masks)
        m = np.asarray(self.stats["mean"], np.float32)[None, :, None, None]
        s = np.asarray(self.stats["std"], np.float32)[None, :, None, None]
        if m.shape[1] != self.pre.shape[1]:
            raise ValueError(f"stats have {m.shape[1]} channels, data has {self.pre.shape[1]}")
        self.pre = (self.pre - m) / s
        self.post = (self.post - m) / s
        self.augment = augment

    @property
    def in_channels(self):
        return self.pre.shape[1]

    def positive_fraction(self):
        v = self.masks != IGNORE_INDEX
        return float((self.masks == 1).sum() / max(v.sum(), 1))

    def __len__(self):
        return len(self.masks)

    def __getitem__(self, i):
        pre, post, m = self.pre[i], self.post[i], self.masks[i]
        if self.augment:  # same geometric transform for both dates and the mask
            k = np.random.randint(4)
            pre, post, m = np.rot90(pre, k, (1, 2)), np.rot90(post, k, (1, 2)), np.rot90(m, k)
            if np.random.rand() < 0.5:
                pre, post, m = pre[:, :, ::-1], post[:, :, ::-1], m[:, ::-1]
        valid = (m != IGNORE_INDEX).astype(np.float32)
        target = (m == 1).astype(np.float32)
        return (torch.from_numpy(np.ascontiguousarray(pre)),
                torch.from_numpy(np.ascontiguousarray(post)),
                torch.from_numpy(np.ascontiguousarray(target))[None],
                torch.from_numpy(np.ascontiguousarray(valid))[None])
