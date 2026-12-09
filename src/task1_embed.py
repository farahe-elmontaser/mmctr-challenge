"""Task 1 - Multimodal item embeddings (128-d) with a learned gate.

Modalities available in MicroLens_1M_x2 (no raw audio / video is shipped):
  text  : txt_emb_BERT (768)            - provided BERT title embedding
  image : img_emb_CLIPRN50 (1024)       - provided CLIP RN50 cover embedding
  title : optional open-source sentence encoder on item_title (see encode_titles)
  tags  : item tags (learned tag embeddings, mean pooled)
  collab: item-id embedding learned from user histories (interaction modality)

Architecture ("gated multimodal unit", generalised to M modalities):
  h_m   = Proj_m(x_m)                          each modality -> 128
  a     = softmax(Gate([h_1..h_M, freq]))      adaptive weight per item and modality
  e     = LayerNorm(sum_m a_m * h_m)           fused 128-d embedding (the deliverable)

Training (train split only, valid split for early stopping only):
  user  = SeqEncoder(e[hist])  (small transformer, discarded afterwards)
  loss  = BCE on the 5 candidates of each impression  +  in-batch sampled-softmax (InfoNCE)
The CTR model is trained separately afterwards on the frozen e (challenge rule).

Fusion variants for the ablation: --fusion gate | concat | fixed | mean,  --modalities text,image,...
Output: outputs/task1/<name>/item_emb.npy  (91718 x 128, row 0 = zeros) + item_info.parquet + gate weights.
"""
from __future__ import annotations

import argparse
import json
import logging
import math
import time
from pathlib import Path

import numpy as np
import polars as pl
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score
from torch import nn

from .data import batch_iter, build_cache, load_item_info, load_split

ROOT = Path(__file__).resolve().parents[1]


def load_modalities(data_dir, title_emb_path=None, need=("text", "image", "tags")):
    raw = pl.read_parquet(Path(data_dir) / "item_raw_feature.parquet").sort("item_id")
    n = raw["item_id"].max() + 1
    ids = raw["item_id"].to_numpy()
    feats = {}

    def place(arr):
        out = np.zeros((n, arr.shape[1]), dtype=np.float32)
        out[ids] = arr
        return out

    if "text" in need:
        feats["text"] = place(np.asarray(raw["txt_emb_BERT"].to_list(), dtype=np.float32))
    if "image" in need:
        feats["image"] = place(np.asarray(raw["img_emb_CLIPRN50"].to_list(), dtype=np.float32))
    if "title" in need:
        assert title_emb_path, "--title_emb required for the 'title' modality"
        feats["title"] = np.load(title_emb_path).astype(np.float32)
        assert feats["title"].shape[0] == n
    return feats, n


def encode_titles(data_dir, out_path, model_name="intfloat/multilingual-e5-base", batch_size=256, column="item_title"):
    """Open-source sentence encoder on titles (run on GPU, e.g. Kaggle). Mean pooled, L2 normalised."""
    from transformers import AutoModel, AutoTokenizer
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    raw = pl.read_parquet(Path(data_dir) / "item_raw_feature.parquet", columns=["item_id", column]).sort("item_id")
    n = raw["item_id"].max() + 1
    tok = AutoTokenizer.from_pretrained(model_name)
    mdl = AutoModel.from_pretrained(model_name).to(dev).eval()
    if dev == "cuda":
        mdl = mdl.half()
    texts = [("query: " if "e5" in model_name else "") + (t or "") for t in raw[column].to_list()]
    outs = []
    with torch.no_grad():
        for i in range(0, len(texts), batch_size):
            b = tok(texts[i:i + batch_size], padding=True, truncation=True, max_length=128, return_tensors="pt").to(dev)
            h = mdl(**b).last_hidden_state
            m = b["attention_mask"].unsqueeze(-1).to(h.dtype)
            outs.append(F.normalize((h * m).sum(1) / m.sum(1), dim=-1).float().cpu())
    emb = np.zeros((n, outs[0].shape[1]), dtype=np.float32)
    emb[raw["item_id"].to_numpy()] = torch.cat(outs).numpy()
    np.save(out_path, emb)
    return out_path


class Proj(nn.Module):
    def __init__(self, d_in, d_out=128, hidden=512, dropout=0.1):
        super().__init__()
        self.net = nn.Sequential(nn.LayerNorm(d_in), nn.Linear(d_in, hidden), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden, d_out))

    def forward(self, x):
        return self.net(x)


class GatedFusion(nn.Module):
    def __init__(self, feats: dict, tags, n_items, modalities, fusion="gate", d=128, n_tags=11740,
                 freq=None, collab_dropout=0.3, fixed_weights=None):
        super().__init__()
        self.mods = list(modalities)
        self.fusion = fusion
        self.collab_dropout = collab_dropout
        for k, v in feats.items():
            if k in self.mods:
                self.register_buffer(f"x_{k}", torch.from_numpy(v), persistent=False)
        self.register_buffer("tags", tags.long(), persistent=False)
        self.register_buffer("freq", torch.from_numpy(freq).float() if freq is not None else torch.zeros(n_items), persistent=False)
        self.proj = nn.ModuleDict({k: Proj(feats[k].shape[1], d) for k in self.mods if k in feats})
        if "tags" in self.mods:
            self.tag_emb = nn.Embedding(n_tags, d, padding_idx=0)
            nn.init.normal_(self.tag_emb.weight, std=0.02)
        if "collab" in self.mods:
            self.id_emb = nn.Embedding(n_items, d, padding_idx=0)
            nn.init.normal_(self.id_emb.weight, std=0.02)
        M = len(self.mods)
        if fusion == "gate":
            self.gate = nn.Sequential(nn.Linear(M * d + 1, 256), nn.GELU(), nn.Linear(256, M))
        elif fusion == "concat":
            self.cat = nn.Sequential(nn.Linear(M * d, 512), nn.GELU(), nn.Linear(512, d))
        w = torch.tensor(fixed_weights or [1.0 / M] * M)
        self.register_buffer("fixed_w", w / w.sum(), persistent=False)
        self.norm = nn.LayerNorm(d)

    def modality_vectors(self, ids):
        hs = []
        for k in self.mods:
            if k == "tags":
                t = self.tags[ids]
                m = (t > 0).float().unsqueeze(-1)
                hs.append((self.tag_emb(t) * m).sum(-2) / m.sum(-2).clamp(min=1))
            elif k == "collab":
                h = self.id_emb(ids)
                avail = (self.freq[ids] > 0).float().unsqueeze(-1)
                if self.training and self.collab_dropout:
                    avail = avail * (torch.rand_like(avail) > self.collab_dropout).float()
                hs.append(h * avail)
            else:
                hs.append(self.proj[k](getattr(self, f"x_{k}")[ids]))
        return torch.stack(hs, -2)  # (..., M, d)

    def weights(self, ids, H):
        if self.fusion == "gate":
            f = torch.log1p(self.freq[ids]).unsqueeze(-1) / 8
            logits = self.gate(torch.cat([H.flatten(-2), f], -1))
            if "collab" in self.mods:  # unseen item -> collab weight impossible
                ci = self.mods.index("collab")
                no = (H[..., ci, :].abs().sum(-1) == 0)
                logits[..., ci] = logits[..., ci].masked_fill(no, -1e4)
            return torch.softmax(logits, -1)
        return self.fixed_w.expand(*H.shape[:-1])

    def forward(self, ids, return_w=False):
        H = self.modality_vectors(ids)
        if self.fusion == "concat":
            e, w = self.cat(H.flatten(-2)), None
        else:
            w = self.weights(ids, H)
            e = (w.unsqueeze(-1) * H).sum(-2)
        e = self.norm(e) * (ids > 0).float().unsqueeze(-1)
        return (e, w) if return_w else e


class Trainer(nn.Module):
    """Embedding model + throw-away user tower used only to learn the embeddings."""

    def __init__(self, fusion: GatedFusion, d=128, n_layers=1, heads=4, max_len=50):
        super().__init__()
        self.f = fusion
        self.pos = nn.Parameter(torch.zeros(1, max_len, d))
        layer = nn.TransformerEncoderLayer(d, heads, 2 * d, 0.1, batch_first=True, norm_first=True, activation="gelu")
        self.enc = nn.TransformerEncoder(layer, n_layers, enable_nested_tensor=False)
        self.att = nn.Linear(d, 1)
        self.out = nn.Sequential(nn.Linear(4 * d, 256), nn.GELU(), nn.Linear(256, 1))
        self.temp = nn.Parameter(torch.tensor(math.log(1 / 0.07)))

    def user(self, hist):
        pad = hist == 0
        s = self.f(hist)
        s = self.enc(s + self.pos[:, -s.size(1):], src_key_padding_mask=pad & ~pad.all(-1, keepdim=True))
        a = self.att(s).squeeze(-1).masked_fill(pad, -1e4)
        return (torch.softmax(a, -1).unsqueeze(-1) * s).sum(1)

    def score(self, u, e):
        return self.out(torch.cat([u, e, u * e, (u - e).abs()], -1)).squeeze(-1)


def item_frequency(train, n_items):
    """How often an item is seen as a clicked item in train histories or train positives (train only)."""
    h = train.hist.reshape(-1).cpu().numpy()
    pos = train.item_id[train.label > 0].cpu().numpy()
    return np.bincount(np.concatenate([h[h > 0], pos]), minlength=n_items).astype(np.float32)


@torch.no_grad()
def eval_auc(model, split, bs, dev, amp):
    model.eval()
    ps = []
    for idx in batch_iter(len(split), bs, False, device=dev):
        with torch.autocast(dev.type, dtype=torch.float16, enabled=amp):
            u = model.user(split.hist[idx])
            ps.append(torch.sigmoid(model.score(u, model.f(split.item_id[idx])).float()).cpu())
    model.train()
    return roc_auc_score(split.label.cpu().numpy(), torch.cat(ps).numpy())


def run(a):
    out = Path(a.out_dir) / a.name
    out.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s",
                        handlers=[logging.FileHandler(out / "log.txt", mode="w"), logging.StreamHandler()], force=True)
    log = logging.getLogger()
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = dev.type == "cuda"
    mods = a.modalities.split(",")
    cache = build_cache(a.data_dir)
    tr = load_split(cache, "train", dev, a.train_limit)
    va = load_split(cache, "valid", dev, a.valid_limit)
    tags, _ = load_item_info(cache)
    feats, n_items = load_modalities(a.data_dir, a.title_emb, need=mods)
    freq = item_frequency(tr, n_items)
    fixed = [float(x) for x in a.fixed_weights.split(",")] if a.fixed_weights else None
    fusion = GatedFusion(feats, tags, n_items, mods, a.fusion, freq=freq, collab_dropout=a.collab_dropout, fixed_weights=fixed)
    model = Trainer(fusion).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd)
    scaler = torch.amp.GradScaler(enabled=amp)
    g = torch.Generator().manual_seed(a.seed)
    # rows are stored impression by impression? not guaranteed -> use pointwise rows + in-batch negatives on positives
    best, bad, t0, step = -1, 0, time.time(), 0
    log.info(f"modalities={mods} fusion={a.fusion} items={n_items} params={sum(p.numel() for p in model.parameters()):,}")
    for ep in range(a.epochs):
        for idx in batch_iter(len(tr), a.batch_size, True, g, device=dev):
            hist, item, y = tr.hist[idx], tr.item_id[idx], tr.label[idx]
            with torch.autocast(dev.type, dtype=torch.float16, enabled=amp):
                u = model.user(hist)
                e = model.f(item)
                bce = F.binary_cross_entropy_with_logits(model.score(u, e).float(), y)
                pos = y > 0
                up, ep_ = F.normalize(u[pos].float(), dim=-1), F.normalize(e[pos].float(), dim=-1)
                logits = up @ ep_.T * model.temp.exp().clamp(max=100)
                same = item[pos].unsqueeze(0) == item[pos].unsqueeze(1)  # duplicates are not negatives
                logits = logits.masked_fill(same & ~torch.eye(len(up), dtype=torch.bool, device=dev), -1e4)
                nce = F.cross_entropy(logits, torch.arange(len(up), device=dev))
                loss = bce + a.nce * nce
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(opt); scaler.update()
            step += 1
            if step % 200 == 0:
                log.info(f"ep{ep} step{step} bce={bce.item():.4f} nce={nce.item():.4f} {(time.time() - t0) / 60:.1f}min")
        auc = eval_auc(model, va, a.batch_size * 2, dev, amp)
        log.info(f"[eval] ep{ep} proxy valid AUC={auc:.5f}")
        if auc > best:
            best, bad = auc, 0
            torch.save(model.state_dict(), out / "best.pt")
        else:
            bad += 1
            for pg in opt.param_groups:
                pg["lr"] *= 0.3
            if bad >= a.patience:
                break
    model.load_state_dict(torch.load(out / "best.pt", map_location=dev))
    model.eval()
    ids = torch.arange(n_items, device=dev)
    with torch.no_grad():
        E, W = [], []
        for i in range(0, n_items, 8192):
            e, w = model.f(ids[i:i + 8192], return_w=True)
            E.append(e.float().cpu()); W.append(w.float().cpu() if w is not None else None)
    E = torch.cat(E).numpy().astype(np.float32)
    E[0] = 0
    np.save(out / "item_emb.npy", E)
    info = pl.read_parquet(Path(a.data_dir) / "item_info.parquet").sort("item_id")
    info = info.with_columns(pl.Series("item_emb_d128", E.astype(np.float64).tolist(), dtype=pl.Array(pl.Float64, 128)))
    info.write_parquet(out / "item_info.parquet")
    summary = {"name": a.name, "modalities": mods, "fusion": a.fusion, "proxy_valid_auc": round(best, 6), "minutes": round((time.time() - t0) / 60, 1)}
    if W[0] is not None:
        Wm = torch.cat(W).numpy()
        seen = freq > 0
        summary["mean_weights_all"] = dict(zip(mods, Wm[1:].mean(0).round(4).tolist()))
        summary["mean_weights_warm"] = dict(zip(mods, Wm[seen].mean(0).round(4).tolist()))
        summary["mean_weights_cold"] = dict(zip(mods, Wm[~seen][1:].mean(0).round(4).tolist())) if (~seen).sum() > 1 else None
        np.save(out / "gate_weights.npy", Wm)
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    log.info(f"RESULT {json.dumps(summary)}")
    return summary


def parse():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="gate_all")
    ap.add_argument("--data_dir", default=str(ROOT / "data/MicroLens_1M_x2"))
    ap.add_argument("--out_dir", default=str(ROOT / "outputs/task1"))
    ap.add_argument("--modalities", default="text,image,tags,collab")
    ap.add_argument("--fusion", default="gate", choices=["gate", "concat", "fixed", "mean"])
    ap.add_argument("--fixed_weights", default=None)
    ap.add_argument("--title_emb", default=None)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--batch_size", type=int, default=4096)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=1e-5)
    ap.add_argument("--nce", type=float, default=0.5)
    ap.add_argument("--collab_dropout", type=float, default=0.3)
    ap.add_argument("--patience", type=int, default=1)
    ap.add_argument("--seed", type=int, default=2025)
    ap.add_argument("--train_limit", type=int, default=None)
    ap.add_argument("--valid_limit", type=int, default=None)
    ap.add_argument("--encode_titles", default=None, help="only encode titles with this HF model and exit")
    return ap.parse_args()


if __name__ == "__main__":
    a = parse()
    if a.encode_titles:
        p = Path(a.out_dir) / "title_emb.npy"
        p.parent.mkdir(parents=True, exist_ok=True)
        print(encode_titles(a.data_dir, p, a.encode_titles))
    else:
        run(a)
