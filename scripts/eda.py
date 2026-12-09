"""Exploratory data analysis for MicroLens_1M_x2 (MM-CTR Challenge).

Usage: python scripts/eda.py --data data/MicroLens_1M_x2 --out reports/eda.json
Writes a JSON summary and prints a readable report.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl


def pad_left(col, L):
    out = np.zeros((len(col), L), dtype=np.int64)
    for i, v in enumerate(col.to_list()):
        v = v[-L:]
        if v:
            out[i, L - len(v):] = v
    return out


def seq_stats(df, name):
    raw_lens = df["hist_seq"].list.len().to_numpy()
    seq = pad_left(df["hist_seq"], 64)
    lens = (seq > 0).sum(1)
    ts_sorted = df["hist_seq_ts"].list.eval(pl.element().diff().fill_null(0).ge(0).all()).list.first().mean()
    hist_before_target = (df["hist_seq_ts"].list.max().fill_null(-1) <= df["timestamp"]).mean()
    return seq, {
        f"{name}_raw_len_pcts": {str(p): float(np.percentile(raw_lens, p)) for p in (0, 50, 95, 100)},
        f"{name}_zeros_inside_raw_seq": int(df["hist_seq"].list.eval((pl.element() == 0).sum()).list.first().sum()),
        f"{name}_hist_ts_sorted_frac": float(ts_sorted),
        f"{name}_hist_before_target_frac": float(hist_before_target),
        f"{name}_ts_range": [int(df["timestamp"].min()), int(df["timestamp"].max())],
        f"{name}_hist_len_mean": float(lens.mean()),
        f"{name}_hist_len_pcts": {str(p): float(np.percentile(lens, p)) for p in (0, 5, 25, 50, 75, 95, 100)},
        f"{name}_hist_empty_frac": float((lens == 0).mean()),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/MicroLens_1M_x2")
    ap.add_argument("--out", default="reports/eda.json")
    a = ap.parse_args()
    d = Path(a.data)
    tr = pl.read_parquet(d / "train.parquet")
    va = pl.read_parquet(d / "valid.parquet")
    te = pl.read_parquet(d / "test_unlabeled.parquet")
    info = pl.read_parquet(d / "item_info.parquet")
    raw = pl.read_parquet(d / "item_raw_feature.parquet", columns=["item_id", "item_title", "item_tags", "likes_level", "views_level"])

    R = {"shapes": {"train": tr.shape, "valid": va.shape, "test": te.shape, "item_info": info.shape, "item_raw": raw.shape}}
    R["nulls"] = {k: {c: int(v) for c, v in zip(df.columns, df.null_count().row(0))} for k, df in [("train", tr), ("valid", va), ("test", te)]}
    R["ctr"] = {"train": float(tr["label"].mean()), "valid": float(va["label"].mean())}

    # users / items
    for k, df in [("train", tr), ("valid", va), ("test", te)]:
        R[f"{k}_n_users"] = df["user_id"].n_unique()
        R[f"{k}_n_items"] = df["item_id"].n_unique()
    tru, tri = set(tr["user_id"].unique().to_list()), set(tr["item_id"].unique().to_list())
    for k, df in [("valid", va), ("test", te)]:
        R[f"{k}_users_in_train"] = float(df["user_id"].is_in(list(tru)).mean())
        R[f"{k}_items_in_train_target"] = float(df["item_id"].is_in(list(tri)).mean())
    R["rows_per_user_train"] = tr.group_by("user_id").len()["len"].describe().to_dicts()
    item_cnt = tr.group_by("item_id").len()["len"]
    R["rows_per_item_train_pcts"] = {str(p): float(np.percentile(item_cnt.to_numpy(), p)) for p in (5, 25, 50, 75, 95, 99, 100)}
    R["items_never_target_in_train"] = int(info.height - 1 - len(tri))

    # sequences
    seq_tr, s = seq_stats(tr, "train"); R.update(s)
    _, s = seq_stats(va, "valid"); R.update(s)
    seq_te, s = seq_stats(te, "test"); R.update(s)
    # target appears in own history?
    tgt = tr["item_id"].to_numpy()
    in_hist = (seq_tr == tgt[:, None]).any(1)
    lab = tr["label"].to_numpy()
    R["train_target_in_history_frac"] = float(in_hist.mean())
    R["train_ctr_target_in_history"] = float(lab[in_hist].mean()) if in_hist.any() else None
    R["train_ctr_target_not_in_history"] = float(lab[~in_hist].mean())

    # same user, several rows: same history?
    g = tr.group_by("user_id").agg(pl.col("hist_seq").n_unique().alias("n_hist"), pl.len().alias("n"))
    R["train_users_with_multiple_histories_frac"] = float((g["n_hist"] > 1).mean())

    # label vs level features
    for c in ("likes_level", "views_level"):
        R[f"ctr_by_{c}"] = {int(r[c]): [round(r["ctr"], 4), r["n"]] for r in tr.group_by(c).agg(pl.col("label").mean().alias("ctr"), pl.len().alias("n")).sort(c).to_dicts()}
    # row-level levels equal to item-level levels?
    m = tr.select("item_id", "likes_level", "views_level").join(raw.select("item_id", pl.col("likes_level").alias("ll"), pl.col("views_level").alias("vl")), on="item_id", how="left")
    R["row_levels_equal_item_levels"] = float(((m["likes_level"] == m["ll"]) & (m["views_level"] == m["vl"])).mean())

    # item popularity vs label (target encoding diagnostic, train only)
    pop = tr.group_by("item_id").agg(pl.len().alias("pop"), pl.col("label").mean().alias("ictr"))
    R["corr_item_pop_vs_item_ctr"] = float(np.corrcoef(np.log1p(pop["pop"].to_numpy()), pop["ictr"].to_numpy())[0, 1])

    # duplicates and leakage checks
    key = ["user_id", "item_id"]
    R["train_dup_user_item"] = int(tr.height - tr.unique(key).height)
    R["valid_pairs_in_train"] = int(va.join(tr.select(key).unique(), on=key, how="semi").height)
    R["test_pairs_in_train"] = int(te.join(tr.select(key).unique(), on=key, how="semi").height)
    R["valid_users_in_test"] = float(va["user_id"].is_in(te["user_id"].unique().to_list()).mean())

    # embeddings
    emb = np.asarray(info["item_emb_d128"].to_list(), dtype=np.float32)[1:]
    R["item_emb_norm_pcts"] = {str(p): float(np.percentile(np.linalg.norm(emb, axis=1), p)) for p in (1, 50, 99)}
    R["item_emb_dim_std_top5"] = sorted(emb.std(0).tolist(), reverse=True)[:5]
    R["item_emb_dim_std_bottom5"] = sorted(emb.std(0).tolist())[:5]
    ev = np.linalg.svd(emb - emb.mean(0), compute_uv=False) ** 2
    R["item_emb_var_explained_10_32_64"] = [float(ev[:k].sum() / ev.sum()) for k in (10, 32, 64)]
    tags = raw["item_tags"].list.len()
    R["item_tags_len_pcts"] = {str(p): float(np.percentile(tags.to_numpy(), p)) for p in (0, 50, 95, 100)}
    R["item_tags_empty_frac"] = float((tags == 0).mean())
    R["title_len_chars_pcts"] = {str(p): float(np.percentile(raw["item_title"].str.len_chars().fill_null(0).to_numpy(), p)) for p in (0, 50, 95, 100)}
    R["title_null"] = int(raw["item_title"].null_count())
    R["title_samples"] = raw["item_title"].head(8).to_list()

    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(R, indent=1, ensure_ascii=False, default=str), encoding="utf-8")
    print(json.dumps(R, indent=1, ensure_ascii=False, default=str))


if __name__ == "__main__":
    main()
