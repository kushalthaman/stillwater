import argparse
import glob
import json
import math
import os
import time
from collections import defaultdict

import pyarrow as pa
import pyarrow.parquet as pq
import pandas as pd
from datasets import Dataset

from stillwater import session as stws
from stillwater.pipeline import extract as p_extract
from stillwater.pipeline import normalize as p_normalize
from stillwater.pipeline import lid as p_lid
from stillwater.pipeline import pii as p_pii
from stillwater.pipeline import harmful as p_harmful
from stillwater.pipeline import quality_rules as p_quality_rules
from stillwater.pipeline import quality_clf as p_quality_clf
from stillwater.pipeline import dedup_exact as p_dedup_exact
from stillwater.pipeline import dedup_minhash as p_dedup_minhash
from stillwater.pipeline import tokenize as p_tokenize
from stillwater.pipeline import pack as p_pack
from stillwater.config import load_config


def count_rows(path: str) -> int:
  rows = 0
  for fp in glob.glob(os.path.join(path, "**", "*.parquet"), recursive=True):
    rows += pq.read_metadata(fp).num_rows
  return rows


def count_bytes(path: str) -> int:
  size = 0
  for fp in glob.glob(os.path.join(path, "**", "*.parquet"), recursive=True):
    try:
      size += os.path.getsize(fp)
    except OSError:
      pass
  return size


def timeit(fn, *a, **k):
  t0 = time.time(); out = fn(*a, **k); dt = time.time() - t0
  return out, dt


def run_stillwater(inp, out, cfg_path):
  cfg = load_config(cfg_path)
  sp = stws.init()
  stats = {"stage_paths": {}}
  loc = out
  stage = os.path.join(out, "01_extract"); loc, dt = timeit(p_extract.run, sp, inp, stage, cfg); stats["extract_s"] = dt; stats["stage_paths"]["01_extract"] = stage
  stage = os.path.join(out, "02_normalize"); loc, dt = timeit(p_normalize.run, sp, loc, stage, cfg); stats["normalize_s"] = dt; stats["stage_paths"]["02_normalize"] = stage
  stage = os.path.join(out, "03_lid"); loc, dt = timeit(p_lid.run, sp, loc, stage, cfg); stats["lid_s"] = dt; stats["stage_paths"]["03_lid"] = stage
  stage = os.path.join(out, "04_pii"); loc, dt = timeit(p_pii.run, sp, loc, stage, cfg); stats["pii_s"] = dt; stats["stage_paths"]["04_pii"] = stage
  stage = os.path.join(out, "05_harmful"); loc, dt = timeit(p_harmful.run, sp, loc, stage, cfg); stats["harmful_s"] = dt; stats["stage_paths"]["05_harmful"] = stage
  stage = os.path.join(out, "06_quality_rules"); loc, dt = timeit(p_quality_rules.run, sp, loc, stage, cfg); stats["rules_s"] = dt; stats["stage_paths"]["06_quality_rules"] = stage
  stage = os.path.join(out, "07_quality_clf"); loc, dt = timeit(p_quality_clf.run, sp, loc, stage, cfg); stats["quality_s"] = dt; stats["stage_paths"]["07_quality_clf"] = stage
  stage = os.path.join(out, "08_dedup"); loc, dt = timeit(p_dedup_exact.run, sp, loc, stage, cfg); stats["dedup_exact_s"] = dt; stats["stage_paths"]["08_dedup"] = stage
  stage = os.path.join(out, "08b_dedup_minhash"); loc, dt = timeit(p_dedup_minhash.run, sp, loc, stage, cfg); stats["dedup_minhash_s"] = dt; stats["stage_paths"]["08b_dedup_minhash"] = stage
  stage = os.path.join(out, "09_tok"); loc, dt = timeit(p_tokenize.run, sp, loc, stage, cfg); stats["tokenize_s"] = dt; stats["stage_paths"]["09_tok"] = stage
  stage = os.path.join(out, "10_pack"); loc, dt = timeit(p_pack.run, sp, loc, stage, cfg); stats["pack_s"] = dt; stats["stage_paths"]["10_pack"] = stage
  stats["final_rows"] = count_rows(loc)
  # per-stage rows and throughput
  stage_rows = {}
  stage_bytes = {}
  for k, p in stats["stage_paths"].items():
    stage_rows[k] = count_rows(p)
    stage_bytes[k] = count_bytes(p)
  stats["stage_rows"] = stage_rows
  stats["stage_bytes"] = stage_bytes
  return stats


def _pairs_from_clusters(assign: dict[str, str]) -> tuple[int, int]:
  groups: dict[str, list[str]] = defaultdict(list)
  for doc, cid in assign.items():
    groups[cid].append(doc)
  total_pairs = 0
  for docs in groups.values():
    n = len(docs)
    if n >= 2:
      total_pairs += n * (n - 1) // 2
  return total_pairs, len(groups)


def _pairwise_metrics(truth: dict[str, str], pred: dict[str, str]) -> dict:
  # collect pairs by grouping
  truth_groups: dict[str, list[str]] = defaultdict(list)
  pred_groups: dict[str, list[str]] = defaultdict(list)
  for d, t in truth.items():
    truth_groups[t].append(d)
  for d, p in pred.items():
    pred_groups[p].append(d)
  # counts
  tp = 0
  P = 0
  for docs in truth_groups.values():
    n = len(docs)
    if n >= 2:
      P += n * (n - 1) // 2
  # build index of pred cluster for fast membership test
  doc_to_pred = pred
  for docs in pred_groups.values():
    n = len(docs)
    if n >= 2:
      pass
  # compute TP by iterating truth clusters
  for docs in truth_groups.values():
    if len(docs) < 2:
      continue
    # count pairs in same pred cluster
    hist: dict[str, int] = defaultdict(int)
    for d in docs:
      hist[doc_to_pred.get(d, f"{d}")] += 1
    for csz in hist.values():
      if csz >= 2:
        tp += csz * (csz - 1) // 2
  # predicted pairs
  PP = 0
  for docs in pred_groups.values():
    n = len(docs)
    if n >= 2:
      PP += n * (n - 1) // 2
  rec = (tp / P) if P > 0 else 1.0
  prec = (tp / PP) if PP > 0 else 1.0
  f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
  return {"pair_recall": rec, "pair_precision": prec, "pair_f1": f1, "true_pairs": P, "pred_pairs": PP, "true_clusters": len(truth_groups), "pred_clusters": len(pred_groups)}


def eval_minhash_on_stage_no_sp(stage_path: str, cfg) -> dict:
  # Read doc_id, best text, cluster_truth
  docs: list[str] = []
  texts: list[str] = []
  truths: list[str | None] = []
  for fp in glob.glob(os.path.join(stage_path, "**", "*.parquet"), recursive=True):
    tbl = pq.read_table(fp)
    cols = set(tbl.column_names)
    if "doc_id" not in cols:
      continue
    did = [str(x) for x in tbl["doc_id"].to_pylist()]
    txt = None
    for name in ("text_redacted", "text_norm", "text_raw", "text"):
      if name in cols:
        txt = tbl[name].to_pylist(); break
    if txt is None:
      txt = [""] * len(did)
    ctr = tbl["cluster_truth"].to_pylist() if "cluster_truth" in cols else [None] * len(did)
    for d, t, c in zip(did, txt, ctr):
      docs.append(d)
      texts.append(t if isinstance(t, str) else (t.as_py() if hasattr(t, "as_py") else ""))
      truths.append(str(c) if c is not None else None)
  # Build truth map
  truth_map = {d: c for d, c in zip(docs, truths) if c is not None}
  # MinHash LSH banding
  from datasketch import MinHash
  num_perm = int(cfg.dedup.minhash.n_hashes)
  n_bands = int(cfg.dedup.minhash.n_bands)
  ngram = int(cfg.dedup.minhash.ngram)
  jmin = float(cfg.dedup.minhash.jaccard_min)
  band_size = max(1, num_perm // max(1, n_bands))
  signatures: list[list[int]] = []
  for t in texts:
    mh = MinHash(num_perm=num_perm)
    for ng in p_dedup_minhash._token_ngrams(t or "", n=ngram):
      mh.update(ng.encode("utf-8"))
    signatures.append(list(mh.hashvalues))
  bands: dict[str, list[int]] = defaultdict(list)
  for idx, sig in enumerate(signatures):
    part = tuple(sig[:band_size]) if sig else (0,)
    import hashlib as _hl
    key = _hl.sha1(str(part).encode("utf-8")).hexdigest()[:16]
    bands[key].append(idx)
  # Greedy clustering within bands
  pred: dict[str, str] = {}
  for group in bands.values():
    if not group:
      continue
    # compute token sets for group
    toks = [set(p_dedup_minhash._token_ngrams(texts[i] or "", n=ngram)) for i in group]
    kept: list[bool] = []
    reps: list[int] = []
    for a in range(len(group)):
      keep = True
      rep = group[a]
      for b in range(a):
        if not kept[b]:
          continue
        if p_dedup_minhash._jaccard(toks[a], toks[b]) >= jmin:
          keep = False
          rep = reps[b]
          break
      kept.append(keep)
      reps.append(rep)
    for i, rep in zip(group, reps):
      pred[docs[i]] = docs[rep]
  # fill singletons
  for d in docs:
    if d not in pred:
      pred[d] = d
  return _pairwise_metrics(truth_map, pred)


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("--input", required=True)
  ap.add_argument("--out", required=True)
  ap.add_argument("--config", required=True)
  ap.add_argument("--results_json", required=False)
  args = ap.parse_args()

  stw = run_stillwater(args.input, args.out, args.config)
  # derive throughput per stage
  per_stage = {}
  key_to_stage = {
    "extract_s": "01_extract",
    "normalize_s": "02_normalize",
    "lid_s": "03_lid",
    "pii_s": "04_pii",
    "harmful_s": "05_harmful",
    "rules_s": "06_quality_rules",
    "quality_s": "07_quality_clf",
    "dedup_exact_s": "08_dedup",
    "dedup_minhash_s": "08b_dedup_minhash",
    "tokenize_s": "09_tok",
    "pack_s": "10_pack",
  }
  for key, secs in [(k, stw[k]) for k in stw.keys() if k.endswith("_s")]:
    stage_key = key_to_stage.get(key)
    rows = stw["stage_rows"].get(stage_key, 0)
    bytes_ = stw["stage_bytes"].get(stage_key, 0)
    per_stage[stage_key] = {
      "seconds": secs,
      "rows": rows,
      "bytes": bytes_,
      "rows_per_s": (rows / secs) if secs > 0 else math.inf,
      "MB_per_s": ((bytes_ / (1024*1024)) / secs) if secs > 0 else math.inf,
    }
  # dedup eval on input to minhash (after quality_clf)
  # open a fresh ephemeral session for eval to avoid reinit clash
  eval_metrics = eval_minhash_on_stage_no_sp(stw["stage_paths"]["07_quality_clf"], load_config(args.config))
  report = {
    "stillwater": {
      "per_stage": per_stage,
      "final_rows": stw["final_rows"],
      "dedup_eval": eval_metrics,
    }
  }
  # Baseline: text-dedup MinHash (python inproc) on the same input stage (07_quality_clf)
  try:
    import text_dedup.minhash as td
    # Load all doc_id + text + truth
    stage_path = stw["stage_paths"]["07_quality_clf"]
    texts = {}
    truth = {}
    for fp in glob.glob(os.path.join(stage_path, "**", "*.parquet"), recursive=True):
      tbl = pq.read_table(fp)
      cols = tbl.column_names
      if "doc_id" not in cols:
        continue
      doc_id = tbl["doc_id"].to_pylist()
      # choose best text column
      text_col = None
      for name in ("text_redacted", "text_norm", "text_raw", "text"):
        if name in cols:
          text_col = tbl[name].to_pylist(); break
      if text_col is None:
        text_col = [""] * len(doc_id)
      if "cluster_truth" in cols:
        ctruth = tbl["cluster_truth"].to_pylist()
      else:
        ctruth = [None] * len(doc_id)
      for d, t, ct in zip(doc_id, text_col, ctruth):
        texts[str(d)] = t if isinstance(t, str) else (t.as_py() if hasattr(t, "as_py") else "")
        if ct is not None:
          truth[str(d)] = str(ct)
    # Compute signatures and clusters with text-dedup defaults
    # We approximate by using their ngrams + union-find.
    ngram = int(load_config(args.config).dedup.minhash.ngram)
    sigs = {k: [h for h in td.ngrams(v or "", ngram)] for k, v in texts.items()}
    # Very lightweight greedy: build clusters by first match of any shared ngram
    inv = defaultdict(list)
    for did, grams in sigs.items():
      for g in grams:
        inv[g].append(did)
    class UF:
      def __init__(self):
        self.parent = {}
      def find(self, x):
        p = self.parent.get(x, x)
        if p != x:
          p = self.parent[x] = self.find(p)
        else:
          self.parent[x] = p
        return p
      def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
          self.parent[rb] = ra
    ufa = UF()
    ids_list = list(texts.keys())
    for g, ids in inv.items():
      if len(ids) < 2:
        continue
      root = ids[0]
      for d in ids[1:]:
        ufa.union(root, d)
    pred = {}
    for d in ids_list:
      pred[d] = str(ufa.find(d))
    td_metrics = _pairwise_metrics(truth, pred)
    report["text_dedup_like"] = {
      "dedup_eval": td_metrics,
      "notes": "approximate ngram union-find baseline",
    }
  except Exception as e:
    report["text_dedup_like_error"] = str(e)

  # Real text-dedup MinHash using its library API
  try:
    import click
    from text_dedup.minhash import main as td_main
    from text_dedup.utils import IOArgs, MetaArgs, MinHashArgs

    # Build input dataset for text-dedup from the same stage as eval (07_quality_clf)
    td_stage = stw["stage_paths"].get("07_quality_clf")
    if td_stage:
      records = []
      for fp in glob.glob(os.path.join(td_stage, "**", "*.parquet"), recursive=True):
        tbl = pq.read_table(fp)
        cols = set(tbl.column_names)
        if "doc_id" not in cols:
          continue
        did = tbl["doc_id"].to_pylist()
        # best text
        text_col = None
        for name in ("text_redacted", "text_norm", "text_raw", "text"):
          if name in cols:
            text_col = tbl[name].to_pylist(); break
        if text_col is None:
          text_col = [""] * len(did)
        ctr = tbl["cluster_truth"].to_pylist() if "cluster_truth" in cols else [None] * len(did)
        for d, t, c in zip(did, text_col, ctr):
          records.append({"doc_id": str(d), "text": t if isinstance(t, str) else (t.as_py() if hasattr(t, "as_py") else ""), "cluster_truth": (str(c) if c is not None else None)})
      df_in = pd.DataFrame(records)
      # Persist as HF dataset so text-dedup can read efficiently
      td_ds_dir = os.path.join(args.out, "_td_ds")
      os.makedirs(td_ds_dir, exist_ok=True)
      ds = Dataset.from_pandas(df_in, preserve_index=False)
      ds.save_to_disk(td_ds_dir)

      # Run text-dedup MinHash
      td_out = os.path.join(args.out, "_text_dedup")
      io_args = IOArgs(path=td_ds_dir, local=True, num_proc=os.cpu_count(), cache_dir=os.path.join(args.out, "_cache"), output=td_out, debug=True, clean_cache=True)
      meta_args = MetaArgs(column="text", batch_size=10000)
      minhash_args = MinHashArgs(num_perm=128, ngram=5, threshold=0.8, b=32, r=4)
      t0 = time.time()
      click.Context(td_main).invoke(td_main, io_args=io_args, meta_args=meta_args, minhash_args=minhash_args)
      td_secs = time.time() - t0

      # Load union-find and compute predicted clusters
      import pickle  # nosec
      with open(os.path.join(td_out, "uf.pkl"), "rb") as f:
        uf = pickle.load(f)  # nosec
      # build predictions using dataset row order as ids
      pred = {}
      for idx in range(len(df_in)):
        comp = uf.find(idx) if hasattr(uf, "find") else uf.parent.get(idx, idx)
        pred[df_in.loc[idx, "doc_id"]] = str(comp)
      truth = {row.doc_id: row.cluster_truth for row in df_in.itertuples() if row.cluster_truth is not None}
      td_metrics_real = _pairwise_metrics(truth, pred)
      td_metrics_real["seconds"] = td_secs
      report["text_dedup"] = {
        "dedup_eval": td_metrics_real,
      }
  except Exception as e:
    report["text_dedup_error"] = str(e)
  if args.results_json:
    os.makedirs(os.path.dirname(args.results_json), exist_ok=True)
    with open(args.results_json, "w") as f:
      json.dump(report, f, indent=2)
  print(json.dumps(report, indent=2))


if __name__ == "__main__":
  main()
