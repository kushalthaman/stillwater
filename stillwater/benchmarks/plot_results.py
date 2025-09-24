import argparse
import json
import os
from typing import Dict, Any, List

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


def load_reports(paths: List[str]) -> List[Dict[str, Any]]:
  reports = []
  for p in paths:
    with open(p, "r") as f:
      rep = json.load(f)
    # infer size from extract rows
    sw = rep.get("stillwater", {})
    size = None
    try:
      size = int(sw.get("per_stage", {}).get("01_extract", {}).get("rows", 0))
    except Exception:
      size = 0
    rep["_meta"] = {"path": p, "size": size}
    reports.append(rep)
  return reports


def load_core_reports(dirpath: str) -> List[Dict[str, Any]]:
  out = []
  for fn in os.listdir(dirpath):
    if not fn.endswith(".json"):
      continue
    with open(os.path.join(dirpath, fn), "r") as f:
      d = json.load(f)
    # infer tool name from keys
    for k, v in d.items():
      rec = {"tool": k, **v}
      rec["_meta"] = {"path": os.path.join(dirpath, fn), "size": "core"}
      out.append(rec)
  return out


def df_stage_perf(reports: List[Dict[str, Any]]) -> pd.DataFrame:
  rows = []
  for rep in reports:
    size = rep["_meta"]["size"]
    sw = rep.get("stillwater", {})
    per = sw.get("per_stage", {})
    for stage, m in per.items():
      rows.append({
        "size": size,
        "stage": stage,
        "seconds": m.get("seconds", 0.0),
        "rows": m.get("rows", 0),
        "bytes": m.get("bytes", 0),
        "rows_per_s": m.get("rows_per_s", 0.0),
        "MB_per_s": m.get("MB_per_s", 0.0),
        "tool": "stillwater",
      })
  return pd.DataFrame(rows)


def df_dedup_eval(reports: List[Dict[str, Any]]) -> pd.DataFrame:
  rows = []
  for rep in reports:
    size = rep["_meta"]["size"]
    for tool in ["stillwater", "text_dedup_like", "dolma", "datatrove"]:
      if tool in rep and isinstance(rep[tool], dict) and isinstance(rep[tool].get("dedup_eval"), dict):
        dv = rep[tool]["dedup_eval"]
        rows.append({
          "size": size,
          "tool": tool,
          "pair_recall": dv.get("pair_recall"),
          "pair_precision": dv.get("pair_precision"),
          "pair_f1": dv.get("pair_f1"),
          "true_pairs": dv.get("true_pairs"),
          "pred_pairs": dv.get("pred_pairs"),
        })
  return pd.DataFrame(rows)


def df_core_eval(core_reports: List[Dict[str, Any]]) -> pd.DataFrame:
  rows = []
  for r in core_reports:
    tool = r.get("tool")
    rows.append({
      "tool": tool,
      "pair_recall": r.get("pair_recall"),
      "pair_precision": r.get("pair_precision"),
      "pair_f1": r.get("pair_f1"),
      "td_precision": r.get("precision") or r.get("td_precision"),
      "td_recall": r.get("recall") or r.get("td_recall"),
      "td_f1": r.get("f1") or r.get("td_f1"),
      "seconds": r.get("seconds"),
    })
  return pd.DataFrame(rows)


def plot_stage_throughput(df: pd.DataFrame, out_dir: str):
  os.makedirs(out_dir, exist_ok=True)
  # Per-size barplots of rows/s by stage
  sizes = sorted(df["size"].unique())
  for sz in sizes:
    d = df[(df["size"] == sz)]
    d = d.sort_values("stage")
    plt.figure(figsize=(10, 4))
    ax = sns.barplot(data=d, x="stage", y="rows_per_s", hue="tool")
    ax.set_title(f"Throughput (rows/s) by stage — size={sz}")
    ax.set_xlabel("stage")
    ax.set_ylabel("rows/s")
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    fp = os.path.join(out_dir, f"throughput_rows_per_s_size{sz}.png")
    plt.savefig(fp, dpi=150)
    plt.close()

  # Stage wall-clock vs size (lines)
  plt.figure(figsize=(9, 5))
  # sum seconds across stages
  tot = df.groupby(["size", "tool"])["seconds"].sum().reset_index(name="total_seconds")
  ax = sns.lineplot(data=tot.sort_values("size"), x="size", y="total_seconds", hue="tool", marker="o")
  ax.set_title("Total wall-clock vs dataset size")
  ax.set_xlabel("documents (size)")
  ax.set_ylabel("total seconds")
  plt.tight_layout()
  fp = os.path.join(out_dir, f"total_seconds_vs_size.png")
  plt.savefig(fp, dpi=150)
  plt.close()


def plot_dedup_curves(df: pd.DataFrame, out_dir: str):
  os.makedirs(out_dir, exist_ok=True)
  if df.empty:
    return
  # Recall vs size
  plt.figure(figsize=(8, 4))
  ax = sns.lineplot(data=df.sort_values("size"), x="size", y="pair_recall", hue="tool", marker="o")
  ax.set_title("Dedup pair recall vs size")
  ax.set_ylim(-0.02, 1.02)
  plt.tight_layout()
  plt.savefig(os.path.join(out_dir, "dedup_recall_vs_size.png"), dpi=150)
  plt.close()

  # Precision vs size
  plt.figure(figsize=(8, 4))
  ax = sns.lineplot(data=df.sort_values("size"), x="size", y="pair_precision", hue="tool", marker="o")
  ax.set_title("Dedup pair precision vs size")
  ax.set_ylim(-0.02, 1.02)
  plt.tight_layout()
  plt.savefig(os.path.join(out_dir, "dedup_precision_vs_size.png"), dpi=150)
  plt.close()

  # F1 vs size
  plt.figure(figsize=(8, 4))
  ax = sns.lineplot(data=df.sort_values("size"), x="size", y="pair_f1", hue="tool", marker="o")
  ax.set_title("Dedup pair F1 vs size")
  ax.set_ylim(-0.02, 1.02)
  plt.tight_layout()
  plt.savefig(os.path.join(out_dir, "dedup_f1_vs_size.png"), dpi=150)
  plt.close()


def write_tables(df_stage: pd.DataFrame, df_dedup: pd.DataFrame, out_md: str):
  lines: List[str] = []
  lines.append("\n## Benchmark Tables\n")
  # Stage perf table per size (stillwater only)
  for sz in sorted(df_stage["size"].unique()):
    d = df_stage[(df_stage["size"] == sz) & (df_stage["tool"] == "stillwater")]
    d = d.sort_values("stage")[["stage", "seconds", "rows", "rows_per_s", "MB_per_s"]]
    lines.append(f"### Stage performance — size={sz}\n")
    lines.append(d.to_markdown(index=False))
    lines.append("")

  if not df_dedup.empty:
    lines.append("### Dedup effectiveness (pairwise)\n")
    d2 = df_dedup.sort_values(["size", "tool"])[["size", "tool", "pair_recall", "pair_precision", "pair_f1", "true_pairs", "pred_pairs"]]
    lines.append(d2.to_markdown(index=False))
    lines.append("")

  with open(out_md, "a") as f:
    f.write("\n".join(lines))


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("--inputs", nargs="+", required=True)
  ap.add_argument("--outdir", required=True)
  ap.add_argument("--report_md", required=True)
  ap.add_argument("--core_dir", required=False)
  args = ap.parse_args()

  reports = load_reports(args.inputs)
  df_s = df_stage_perf(reports)
  df_d = df_dedup_eval(reports)

  os.makedirs(args.outdir, exist_ok=True)
  plot_stage_throughput(df_s, args.outdir)
  plot_dedup_curves(df_d, args.outdir)
  write_tables(df_s, df_d, args.report_md)
  if args.core_dir:
    core_reports = load_core_reports(args.core_dir)
    dcore = df_core_eval(core_reports)
    with open(args.report_md, "a") as f:
      f.write("\n### Pinecone/core-2020-05-10 (pairwise and text-dedup style)\n\n")
      if not dcore.empty:
        f.write(dcore.to_markdown(index=False))
        f.write("\n")


if __name__ == "__main__":
  main()
