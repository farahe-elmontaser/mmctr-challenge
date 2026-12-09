"""Train / evaluate one CTR configuration and log it.

python -m src.train --name din_base --model DIN --embedding_dim 64 --epochs 10
python -m src.train --config configs/transformer.json

Each run writes outputs/<name>/{config.json, best.pt, log.txt, valid_pred.npy, test_pred.npy}
and appends one row to outputs/experiments.csv. Selection uses the official
validation split only; test labels are never available.
"""
from __future__ import annotations

import argparse
import csv
import json
import logging
import math
import os
import random
import time
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import log_loss, roc_auc_score

from .data import batch_iter, build_cache, group_ids, load_item_info, load_split
from .models import build_model

ROOT = Path(__file__).resolve().parents[1]

DEFAULTS = dict(
    name="run", model="DIN", data_dir=str(ROOT / "data/MicroLens_1M_x2"), cache_dir=None, emb_path=None,
    out_dir=str(ROOT / "outputs"), seed=20242025, epochs=10, batch_size=8192, learning_rate=1e-3,
    weight_decay=0.0, embedding_regularizer=1e-6, net_regularizer=0.0, embedding_dim=64, net_dropout=0.1,
    patience=2, lr_decay=0.1, max_grad_norm=10.0, eval_every=0, listwise=0.0, train_limit=None, valid_limit=None,
    amp=True, warmup_steps=0, scheduler="plateau", predict_test=True, tag="",
)


def set_seed(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def inputs(split, idx):
    return {"hist": split.hist[idx], "item": split.item_id[idx], "likes": split.likes[idx], "views": split.views[idx]}


@torch.no_grad()
def predict(model, split, batch_size, device, amp):
    model.eval()
    out = []
    for idx in batch_iter(len(split), batch_size * 2, False, device=device):
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16 if device.type == "cpu" else torch.float16, enabled=amp):
            out.append(torch.sigmoid(model(inputs(split, idx)).float()).cpu())
    return torch.cat(out).numpy().astype(np.float64)


def evaluate(y, p):
    return {"auc": float(roc_auc_score(y, p)), "logloss": float(log_loss(y, np.clip(p, 1e-7, 1 - 1e-7)))}


def write_submission(pred, path_zip):
    """Official format: prediction.csv with columns ID, Task1&2, zipped."""
    path_zip = Path(path_zip)
    path_zip.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame({"ID": np.arange(len(pred)), "Task1&2": pred})
    assert np.isfinite(df["Task1&2"]).all() and df["Task1&2"].between(0, 1).all()
    csv_path = path_zip.with_suffix(".csv")
    df.to_csv(csv_path, index=False)
    with zipfile.ZipFile(path_zip, "w", zipfile.ZIP_DEFLATED) as z:
        z.write(csv_path, "prediction.csv")
    return path_zip


def run(cfg: dict):
    cfg = {**DEFAULTS, **cfg}
    out = Path(cfg["out_dir"]) / cfg["name"]
    out.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s",
                        handlers=[logging.FileHandler(out / "log.txt", mode="w"), logging.StreamHandler()], force=True)
    log = logging.getLogger()
    (out / "config.json").write_text(json.dumps(cfg, indent=1))
    set_seed(cfg["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = bool(cfg["amp"]) and device.type == "cuda"
    if device.type == "cpu":
        torch.set_num_threads(os.cpu_count())
    log.info(f"device={device} cfg={json.dumps(cfg)}")

    cache = build_cache(cfg["data_dir"], cfg["cache_dir"])
    tr = load_split(cache, "train", device, cfg["train_limit"])
    va = load_split(cache, "valid", device, cfg["valid_limit"])
    tags, emb = load_item_info(cache, cfg["emb_path"])
    model = build_model(cfg["model"], tags, emb, **cfg).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    log.info(f"model={cfg['model']} params={n_params:,}")

    opt = torch.optim.Adam(model.parameters(), lr=cfg["learning_rate"], weight_decay=cfg["weight_decay"])
    scaler = torch.amp.GradScaler(enabled=amp)
    groups = group_ids(tr) if cfg["listwise"] > 0 else None
    steps_per_epoch = math.ceil(len(tr) / cfg["batch_size"])
    total_steps = steps_per_epoch * cfg["epochs"]
    g = torch.Generator().manual_seed(cfg["seed"])
    yv = va.label.cpu().numpy()

    best, best_ep, bad, step, history = -1.0, -1, 0, 0, []
    t0 = time.time()
    eval_every = cfg["eval_every"] or steps_per_epoch
    stop = False
    for ep in range(cfg["epochs"]):
        model.train()
        run_loss, nb = 0.0, 0
        for idx in batch_iter(len(tr), cfg["batch_size"], True, g, groups, device):
            if cfg["scheduler"] == "cosine":
                lr = cfg["learning_rate"] * min(1.0, (step + 1) / max(1, cfg["warmup_steps"])) * 0.5 * (1 + math.cos(math.pi * min(1.0, step / total_steps)))
                for pg in opt.param_groups:
                    pg["lr"] = lr
            x = inputs(tr, idx)
            y = tr.label[idx]
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
                logit = model(x).float()
            loss = F.binary_cross_entropy_with_logits(logit, y)
            if groups is not None:
                lg = logit.view(-1, 5)
                loss = loss + cfg["listwise"] * F.cross_entropy(lg, y.view(-1, 5).argmax(-1))
            reg = model.reg_loss(cfg["embedding_regularizer"], cfg["net_regularizer"])
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss + reg).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["max_grad_norm"])
            scaler.step(opt); scaler.update()
            run_loss += loss.item(); nb += 1; step += 1
            if step % 200 == 0:
                log.info(f"ep{ep} step{step}/{total_steps} loss={run_loss / nb:.5f} {(time.time() - t0) / 60:.1f}min")
            if step % eval_every == 0 or step == (ep + 1) * steps_per_epoch:
                pv = predict(model, va, cfg["batch_size"], device, amp)
                m = evaluate(yv, pv)
                history.append({"epoch": ep, "step": step, **m, "train_loss": run_loss / max(nb, 1)})
                log.info(f"[eval] ep{ep} step{step} valid AUC={m['auc']:.5f} logloss={m['logloss']:.5f}")
                model.train()
                if m["auc"] > best + 1e-5:
                    best, best_ep, bad = m["auc"], ep, 0
                    torch.save(model.state_dict(), out / "best.pt")
                    np.save(out / "valid_pred.npy", pv)
                else:
                    bad += 1
                    if cfg["scheduler"] == "plateau":
                        for pg in opt.param_groups:
                            pg["lr"] *= cfg["lr_decay"]
                        log.info(f"lr -> {opt.param_groups[0]['lr']:.2e}")
                    if bad >= cfg["patience"]:
                        stop = True
                        break
        if stop:
            break

    model.load_state_dict(torch.load(out / "best.pt", map_location=device))
    pv = np.load(out / "valid_pred.npy")
    m = evaluate(yv, pv)
    res = {"name": cfg["name"], "model": cfg["model"], "valid_auc": round(m["auc"], 6), "valid_logloss": round(m["logloss"], 6),
           "best_epoch": best_ep, "params": n_params, "minutes": round((time.time() - t0) / 60, 1),
           "emb": Path(cfg["emb_path"]).name if cfg["emb_path"] else "official_d128", "tag": cfg["tag"],
           "config": json.dumps({k: v for k, v in cfg.items() if k not in ("data_dir", "cache_dir", "out_dir")})}
    if cfg["predict_test"] and cfg["train_limit"] is None:
        te = load_split(cache, "test", device)
        pt = predict(model, te, cfg["batch_size"], device, amp)
        assert len(pt) == len(te) and np.isfinite(pt).all()
        np.save(out / "test_pred.npy", pt)
        res["submission"] = str(write_submission(pt, out / f"{cfg['name']}.zip"))
    (out / "history.json").write_text(json.dumps(history, indent=1))
    (out / "result.json").write_text(json.dumps(res, indent=1))
    csv_path = Path(cfg["out_dir"]) / "experiments.csv"
    new = not csv_path.exists()
    with open(csv_path, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["name", "model", "emb", "valid_auc", "valid_logloss", "best_epoch", "params", "minutes", "tag", "submission", "config"])
        if new:
            w.writeheader()
        w.writerow({k: res.get(k, "") for k in w.fieldnames})
    log.info(f"RESULT {json.dumps({k: v for k, v in res.items() if k != 'config'})}")
    return res


def parse():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None, help="json file with overrides")
    for k, v in DEFAULTS.items():
        t = type(v) if v is not None and not isinstance(v, bool) else str
        if isinstance(v, bool):
            ap.add_argument(f"--{k}", type=lambda s: s.lower() in ("1", "true", "yes"), default=None)
        else:
            ap.add_argument(f"--{k}", type=t, default=None)
    a, extra = ap.parse_known_args()
    cfg = json.loads(Path(a.config).read_text()) if a.config else {}
    cfg.update({k: v for k, v in vars(a).items() if v is not None and k != "config"})
    # free-form model kwargs: --n_layers 2 --use_sim false ...
    for i in range(0, len(extra), 2):
        k, v = extra[i].lstrip("-"), extra[i + 1]
        cfg[k] = json.loads(v) if v[:1] in "[{0123456789-" or v in ("true", "false") else v
    for k in ("train_limit", "valid_limit"):
        if isinstance(cfg.get(k), str):
            cfg[k] = int(cfg[k])
    return cfg


if __name__ == "__main__":
    run(parse())
