"""Run a list of experiments sequentially (skips runs already in experiments.csv) and print the leaderboard.

python scripts/run_plan.py plans/task2.json
A plan is a JSON list of {"kind": "ctr"|"task1"|"title", ...args}.
"ctr" entries may use "emb_from": "<task1 run name>" to evaluate a Task 1 embedding.
"""
import json
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def done_names(out_dir):
    p = Path(out_dir) / "experiments.csv"
    return set(pd.read_csv(p)["name"]) if p.exists() else set()


def main(plan_path, out_dir=str(ROOT / "outputs")):
    plan = json.loads(Path(plan_path).read_text())
    for i, cfg in enumerate(plan):
        cfg = dict(cfg)
        kind = cfg.pop("kind", "ctr")
        t0 = time.time()
        if kind == "ctr":
            if cfg["name"] in done_names(out_dir):
                print(f"skip {cfg['name']}"); continue
            if "emb_from" in cfg:
                cfg["emb_path"] = str(Path(out_dir) / "task1" / cfg.pop("emb_from") / "item_emb.npy")
            cfg.setdefault("out_dir", out_dir)
            args = [sys.executable, "-m", "src.train"]
            for k, v in cfg.items():
                args += [f"--{k}", json.dumps(v) if isinstance(v, (list, dict, bool)) else str(v)]
        elif kind == "task1":
            if (Path(out_dir) / "task1" / cfg["name"] / "summary.json").exists():
                print(f"skip {cfg['name']}"); continue
            args = [sys.executable, "-m", "src.task1_embed", "--out_dir", str(Path(out_dir) / "task1")]
            for k, v in cfg.items():
                args += [f"--{k}", str(v)]
        elif kind == "title":
            if (Path(out_dir) / "task1" / "title_emb.npy").exists():
                print("skip title encoding"); continue
            args = [sys.executable, "-m", "src.task1_embed", "--out_dir", str(Path(out_dir) / "task1"), "--encode_titles", cfg["model"]]
        print(f"\n===== [{i + 1}/{len(plan)}] {kind} {cfg.get('name', '')}\n{' '.join(args)}", flush=True)
        r = subprocess.run(args, cwd=ROOT)
        print(f"----- exit={r.returncode} {(time.time() - t0) / 60:.1f} min", flush=True)
    leaderboard(out_dir)


def leaderboard(out_dir):
    p = Path(out_dir) / "experiments.csv"
    if p.exists():
        df = pd.read_csv(p).sort_values("valid_auc", ascending=False)
        print("\n=== CTR leaderboard (official valid split) ===")
        print(df[["name", "model", "emb", "valid_auc", "valid_logloss", "best_epoch", "minutes"]].to_string(index=False))
    rows = [json.loads(s.read_text()) for s in (Path(out_dir) / "task1").glob("*/summary.json")]
    if rows:
        print("\n=== Task 1 embedding models (proxy AUC of the embedding trainer) ===")
        print(pd.DataFrame(rows)[["name", "fusion", "modalities", "proxy_valid_auc"]].to_string(index=False))


if __name__ == "__main__":
    main(*sys.argv[1:])
