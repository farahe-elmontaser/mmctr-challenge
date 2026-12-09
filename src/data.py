"""Data loading for MicroLens_1M_x2.

Everything is converted once to compact numpy arrays (cached in data/cache/*.npz)
and then served by an in-memory batch iterator. This is far faster than the
pandas-based collator of the official baseline, and gives the same inputs:
  - row features : likes_level, views_level  (categorical, vocab 11)
  - item features: item_id, item_tags (5 tags), item_emb_d128 (frozen, 128-d)
  - hist_seq     : last 50 clicked item ids, left padded with 0
user_id and timestamp are kept as *meta* only (grouping / analysis), never as
model inputs, as in the official feature configuration.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl
import torch

SPLITS = {"train": "train.parquet", "valid": "valid.parquet", "test": "test_unlabeled.parquet"}
MAX_LEN = 50


def _pad_left(col: pl.Series, L: int) -> np.ndarray:
    lens = col.list.len().to_numpy()
    flat = col.explode().fill_null(0).to_numpy().astype(np.int32)
    out = np.zeros((len(col), L), dtype=np.int32)
    offs = np.concatenate([[0], np.cumsum(lens)])
    if np.all(lens == lens[0]) and lens[0] >= L:  # fast path: fixed-length lists
        return flat.reshape(len(col), lens[0])[:, -L:].copy()
    for i in range(len(col)):
        v = flat[offs[i]:offs[i + 1]][-L:]
        if len(v):
            out[i, L - len(v):] = v
    return out


def build_cache(data_dir: str | Path, cache_dir: str | Path | None = None) -> Path:
    data_dir = Path(data_dir)
    cache_dir = Path(cache_dir or data_dir.parent / "cache")
    cache_dir.mkdir(parents=True, exist_ok=True)
    for split, fn in SPLITS.items():
        out = cache_dir / f"{split}.npz"
        if out.exists():
            continue
        df = pl.read_parquet(data_dir / fn)
        hist = _pad_left(df["hist_seq"], MAX_LEN)
        # history items must be left-padded: zeros only on the left
        lab = df["label"].fill_null(0).fill_nan(0).to_numpy().astype(np.float32) if df["label"].dtype.is_float() else df["label"].to_numpy().astype(np.float32)
        np.savez(out,
                 hist=hist,
                 item_id=df["item_id"].to_numpy().astype(np.int32),
                 likes=df["likes_level"].to_numpy().astype(np.int64),
                 views=df["views_level"].to_numpy().astype(np.int64),
                 label=lab,
                 user_id=df["user_id"].to_numpy().astype(np.int64),
                 ts=df["timestamp"].to_numpy().astype(np.int64))
        del df
    out = cache_dir / "item_info.npz"
    if not out.exists():
        info = pl.read_parquet(data_dir / "item_info.parquet").sort("item_id")
        assert info["item_id"].to_list() == list(range(info.height)), "item_info must be indexed by item_id"
        np.savez(out,
                 tags=np.asarray(info["item_tags"].to_list(), dtype=np.int64),
                 emb=np.asarray(info["item_emb_d128"].to_list(), dtype=np.float32))
    return cache_dir


@dataclass
class Split:
    hist: torch.Tensor
    item_id: torch.Tensor
    likes: torch.Tensor
    views: torch.Tensor
    label: torch.Tensor
    user_id: np.ndarray
    ts: np.ndarray

    def __len__(self):
        return len(self.item_id)

    def to(self, device):
        for k in ("hist", "item_id", "likes", "views", "label"):
            setattr(self, k, getattr(self, k).to(device))
        return self


def load_split(cache_dir, split, device="cpu", limit=None) -> Split:
    z = np.load(Path(cache_dir) / f"{split}.npz")
    sl = slice(0, limit)
    return Split(hist=torch.from_numpy(z["hist"][sl]).long(),
                 item_id=torch.from_numpy(z["item_id"][sl]).long(),
                 likes=torch.from_numpy(z["likes"][sl]),
                 views=torch.from_numpy(z["views"][sl]),
                 label=torch.from_numpy(z["label"][sl]),
                 user_id=z["user_id"][sl], ts=z["ts"][sl]).to(device)


def load_item_info(cache_dir, emb_path: str | None = None):
    """Item tables. `emb_path` lets Task 1 plug in a new (N_items, 128) embedding (.npy or item_info parquet)."""
    z = np.load(Path(cache_dir) / "item_info.npz")
    emb = z["emb"]
    if emb_path:
        if str(emb_path).endswith(".npy"):
            emb = np.load(emb_path).astype(np.float32)
        else:
            info = pl.read_parquet(emb_path).sort("item_id")
            emb = np.asarray(info["item_emb_d128"].to_list(), dtype=np.float32)
        assert emb.shape == z["emb"].shape, f"embedding shape {emb.shape} != {z['emb'].shape}"
        assert np.allclose(emb[0], 0), "row 0 (padding) must stay zero"
    return torch.from_numpy(z["tags"]), torch.from_numpy(emb)


def group_ids(split: Split) -> np.ndarray:
    """Impression id = (user_id, timestamp): 5 candidates, exactly 1 click. Used only for listwise training."""
    key = split.user_id.astype(np.int64) * (1 << 36) + (split.ts - split.ts.min())
    _, gid = np.unique(key, return_inverse=True)
    return gid


def batch_iter(n, batch_size, shuffle, generator=None, groups=None, device="cpu"):
    """Yield index tensors. With `groups`, whole impressions are kept together (rows sorted by group)."""
    if groups is None:
        idx = torch.randperm(n, generator=generator) if shuffle else torch.arange(n)
        for i in range(0, n, batch_size):
            yield idx[i:i + batch_size].to(device)
    else:
        order = np.argsort(groups, kind="stable")
        g_sorted = groups[order]
        starts = np.flatnonzero(np.r_[True, g_sorted[1:] != g_sorted[:-1]])
        sizes = np.diff(np.r_[starts, len(order)])
        assert np.all(sizes == sizes[0]), "all impressions must have the same size"
        k = sizes[0]
        mat = torch.from_numpy(order.reshape(-1, k))
        perm = torch.randperm(len(mat), generator=generator) if shuffle else torch.arange(len(mat))
        gb = max(1, batch_size // k)
        for i in range(0, len(mat), gb):
            yield mat[perm[i:i + gb]].reshape(-1).to(device)
