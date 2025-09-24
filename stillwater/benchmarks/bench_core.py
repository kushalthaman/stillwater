from __future__ import annotations

import argparse
import json
import os
import time
from collections import defaultdict
from typing import Dict, List

from datasets import load_dataset, Dataset
from datasketch import MinHash

from .compare_tools import _pairwise_metrics
from ..pipeline import dedup_minhash as p_dedup_minhash
from ..smallpond_nodes.simhash import simhash64, band_keys
import pickle  # nosec
import click
from text_dedup.minhash import main as td_minhash_main
from text_dedup.utils import IOArgs as TDIO, MetaArgs as TDMeta, MinHashArgs as TDMinHash
from .. import session as stws
from ..config import load_config as stw_load_config
from ..pipeline import dedup_minhash as stw_dedup_minhash
from ..ops.tables import compact_parquet, vacuum_dir, snapshot_dir
from ..utils import parquet_glob


def build_truth(doc_ids: List[str], core_ids: List[str]) -> Dict[str, str]:
  # Use core_id as cluster truth; if missing, keep None and skip
  truth: Dict[str, str] = {}
  for did, cid in zip(doc_ids, core_ids):
    if cid is None:
      continue
    truth[str(did)] = str(cid)
  return truth


class UF:
  def __init__(self, n: int):
    self.p = list(range(n))
    self.r = [0]*n
  def find(self, x: int) -> int:
    while self.p[x] != x:
      self.p[x] = self.p[self.p[x]]
      x = self.p[x]
    return x
  def union(self, a: int, b: int):
    ra, rb = self.find(a), self.find(b)
    if ra == rb:
      return
    if self.r[ra] == self.r[rb]:
      self.p[rb] = ra; self.r[ra] += 1
    elif self.r[ra] > self.r[rb]:
      self.p[rb] = ra
    else:
      self.p[ra] = rb


def _td_tokens(text: str, min_token_len: int = 1):
  import re
  NON_ALPHA = re.compile(r"\W", re.UNICODE)
  if not text:
    return []
  return [t for t in NON_ALPHA.split(text.lower()) if len(t) >= min_token_len]


def _optimal_params(num_perm: int, threshold: float) -> tuple[int, int]:
  try:
    from text_dedup.minhash import optimal_param  # type: ignore
    b, r = optimal_param(num_perm=num_perm, threshold=threshold)
    return int(b), int(r)
  except Exception:
    r = max(1, min(8, num_perm // 16))
    b = max(1, num_perm // r)
    return b, r


def minhash_pred_clusters(texts: List[str], num_perm: int, ngram: int, n_bands: int, jmin: float, min_token_len: int = 1, prune_type: str = "edit", prune_threshold: float = 0.85) -> Dict[str, str]:
  # compute signatures
  signatures: List[List[int]] = []
  for t in texts:
    mh = MinHash(num_perm=num_perm)
    for ng in p_dedup_minhash._token_ngrams(t or "", n=ngram, min_token_len=min_token_len):
      mh.update(ng.encode("utf-8"))
    signatures.append(list(mh.hashvalues))
  # banding using optimal parameters (multi-band)
  b, r = _optimal_params(num_perm=num_perm, threshold=jmin)
  if n_bands and n_bands > 0:
    b = n_bands
    r = max(1, num_perm // b)
  bands: Dict[str, List[int]] = defaultdict(list)
  for i, sig in enumerate(signatures):
    if not sig:
      bands["0" * 8].append(i)
      continue
    for bi in range(b):
      start = bi * r
      end = min(num_perm, (bi + 1) * r)
      if start >= end:
        break
      part = tuple(sig[start:end])
      key = str(hash((bi, part)))
      bands[key].append(i)
  # union-find clustering within bands with jaccard recheck
  n = len(texts)
  uf = UF(n)
  token_sets = [set(p_dedup_minhash._token_ngrams(t or "", n=ngram, min_token_len=min_token_len)) for t in texts]
  for idxs in bands.values():
    m = len(idxs)
    if m <= 1:
      continue
    # Build tf-idf stats once per band if needed
    if prune_type == "tfidf":
      from collections import Counter
      import math
      df = Counter()
      for i in idxs:
        df.update(token_sets[i])
      N = float(m)
      idf = {t: (1.0 + math.log((N + 1.0) / (df[t] + 1.0))) for t in df}
      norms = {}
      for i in idxs:
        s = 0.0
        for t in token_sets[i]:
          w = idf.get(t, 0.0)
          s += w * w
        norms[i] = math.sqrt(s) if s > 0 else 1.0
    for a in range(m):
      i = idxs[a]
      for b_ in range(a):
        j = idxs[b_]
        sim = p_dedup_minhash._jaccard(token_sets[i], token_sets[j])
        if sim >= jmin:
          if prune_type == "none":
            uf.union(i, j)
          elif prune_type == "jaccard":
            if sim >= prune_threshold:
              uf.union(i, j)
          elif prune_type == "edit":
            try:
              from rapidfuzz import fuzz  # type: ignore
              score = fuzz.token_set_ratio(texts[i] or "", texts[j] or "") / 100.0
            except Exception:
              score = 1.0
            if score >= prune_threshold:
              uf.union(i, j)
          elif prune_type == "tfidf":
            inter = token_sets[i] & token_sets[j]
            dot = 0.0
            for t in inter:
              w = idf.get(t, 0.0)
              dot += w * w
            sim_c = dot / (norms[i] * norms[j]) if norms[i] > 0 and norms[j] > 0 else 0.0
            if sim_c >= prune_threshold:
              uf.union(i, j)
  pred: Dict[str, str] = {}
  for i in range(n):
    pred[str(i)] = str(uf.find(i))
  return pred


def simhash_pred_clusters(texts: List[str], ngram: int, f_bits: int, bit_diff: int, num_bands: int) -> Dict[str, str]:
  sigs = [simhash64(t or "", ngram=ngram, f_bits=f_bits) & 0xFFFFFFFFFFFFFFFF for t in texts]
  bands: Dict[str, List[int]] = defaultdict(list)
  for i, sig in enumerate(sigs):
    for k in band_keys(sig, f_bits=f_bits, num_bands=num_bands):
      bands[k].append(i)
  pred: Dict[str, str] = {}
  for idxs in bands.values():
    kept: List[bool] = []
    reps: List[int] = []
    for a, i in enumerate(idxs):
      keep = True
      rep = i
      for b, j in enumerate(idxs[:a]):
        if not kept[b]:
          continue
        # hamming distance via xor bit_count
        if ((sigs[i] ^ sigs[j]) & 0xFFFFFFFFFFFFFFFF).bit_count() <= bit_diff:
          keep = False
          rep = reps[b]
          break
      kept.append(keep)
      reps.append(rep)
    for i, r in zip(idxs, reps):
      pred[str(i)] = str(r)
  for i in range(len(texts)):
    if str(i) not in pred:
      pred[str(i)] = str(i)
  return pred


def run_core_bench(out_json: str, num_perm: int = 128, ngram: int = 5, n_bands: int = 32, jmin: float = 0.8, min_token_len: int = 1, prune_type: str = "edit", prune_threshold: float = 0.85):
  ds = load_dataset("pinecone/core-2020-05-10-deduplication", split="train")
  texts = [(t or "") + " " + (a or "") for t, a in zip(ds["processed_title"], ds["processed_abstract"])]
  doc_ids = [str(i) for i in range(len(texts))]
  core_ids = [str(c) if c is not None else None for c in ds["core_id"]]
  truth = build_truth(doc_ids, core_ids)
  t0 = time.time()
  pred = minhash_pred_clusters(texts, num_perm=num_perm, ngram=ngram, n_bands=n_bands, jmin=jmin, min_token_len=min_token_len, prune_type=prune_type, prune_threshold=prune_threshold)
  secs = time.time() - t0
  metrics = _pairwise_metrics(truth, {doc_ids[i]: pred[str(i)] for i in range(len(texts))})
  metrics["seconds"] = secs
  # Also compute text-dedup-style metrics using labelled_duplicates
  # Build per-core_id labelled duplicates set
  labels = {}
  for cid, dups in zip(core_ids, ds["labelled_duplicates"]):
    if cid is None:
      continue
    try:
      lab = set(str(x) for x in (dups or []))
    except Exception:
      lab = set()
    labels[str(cid)] = lab
  # Build predicted neighbor core_ids for each doc from pred clusters
  cluster_to_indices: Dict[str, List[int]] = defaultdict(list)
  for i in range(len(texts)):
    cluster_to_indices[pred[str(i)]].append(i)
  total_prec = 0.0
  total_rec = 0.0
  total = 0
  for i in range(len(texts)):
    cid = core_ids[i]
    if cid is None:
      continue
    true_set = labels.get(str(cid), set())
    # predicted set: neighbor core_ids in same cluster (exclude self core_id)
    neigh = set()
    for j in cluster_to_indices[pred[str(i)]]:
      if j == i:
        continue
      if core_ids[j] is not None:
        neigh.add(str(core_ids[j]))
    if len(true_set) == 0 and len(neigh) == 0:
      pr = 1.0; rc = 1.0
    else:
      inter = len(true_set & neigh)
      pr = inter / max(1, len(neigh))
      rc = inter / max(1, len(true_set))
    total_prec += pr
    total_rec += rc
    total += 1
  if total > 0:
    td_prec = total_prec / total
    td_rec = total_rec / total
    td_f1 = (2 * td_prec * td_rec / (td_prec + td_rec)) if (td_prec + td_rec) > 0 else 0.0
  else:
    td_prec = td_rec = td_f1 = 0.0
  td_metrics = {"precision": td_prec, "recall": td_rec, "f1": td_f1}
  os.makedirs(os.path.dirname(out_json), exist_ok=True)
  with open(out_json, "w") as f:
    json.dump({"stillwater_minhash": metrics, "stillwater_minhash_textdedup_style": td_metrics}, f, indent=2)
  return {**metrics, **{f"td_{k}": v for k, v in td_metrics.items()}}


def run_core_suite(out_dir: str):
  os.makedirs(out_dir, exist_ok=True)
  results = {}
  # MinHash defaults
  results["stw_minhash_np128_ng5_b32_t0.8.json"] = run_core_bench(os.path.join(out_dir, "stw_minhash_np128_ng5_b32_t0.8.json"))
  # MinHash variants
  for np_ in (64, 256):
    nb = 16 if np_ == 64 else 64
    res = run_core_bench(os.path.join(out_dir, f"stw_minhash_np{np_}.json"), num_perm=np_, ngram=5, n_bands=nb, jmin=0.8)
    results[f"stw_minhash_np{np_}.json"] = res
  # SimHash default
  ds = load_dataset("pinecone/core-2020-05-10-deduplication", split="train")
  texts = [(t or "") + " " + (a or "") for t, a in zip(ds["processed_title"], ds["processed_abstract"])]
  doc_ids = [str(i) for i in range(len(texts))]
  core_ids = [str(c) if c is not None else None for c in ds["core_id"]]
  truth = build_truth(doc_ids, core_ids)
  t0 = time.time()
  pred = simhash_pred_clusters(texts, ngram=3, f_bits=64, bit_diff=3, num_bands=4)
  secs = time.time() - t0
  metrics = _pairwise_metrics(truth, {doc_ids[i]: pred[str(i)] for i in range(len(texts))})
  metrics["seconds"] = secs
  sim_path = os.path.join(out_dir, "stw_simhash_f64_bd3_nb4.json")
  with open(sim_path, "w") as f:
    json.dump({"stillwater_simhash": metrics}, f, indent=2)
  results[os.path.basename(sim_path)] = metrics
  return results


def run_text_dedup_minhash_core(out_dir: str):
  os.makedirs(out_dir, exist_ok=True)
  ds = load_dataset("pinecone/core-2020-05-10-deduplication", split="train")
  texts = [(t or "") + " " + (a or "") for t, a in zip(ds["processed_title"], ds["processed_abstract"])]
  # build HF dataset on disk for text_dedup
  temp_ds_dir = os.path.join(out_dir, "_td_ds_core")
  Dataset.from_dict({"text": texts}).save_to_disk(temp_ds_dir)
  td_out = os.path.join(out_dir, "text_dedup_minhash_core")
  io = TDIO(path=temp_ds_dir, output=td_out, local=True, debug=True, clean_cache=False, num_proc=os.cpu_count() or 1, cache_dir=os.path.join(out_dir, "_cache"))
  meta = TDMeta(column="text", batch_size=10000, idx_column=None)
  args = TDMinHash(num_perm=128, ngram=5, threshold=0.8, b=32, r=4)
  t0 = time.time()
  click.Context(td_minhash_main).invoke(td_minhash_main, io_args=io, meta_args=meta, minhash_args=args)
  secs = time.time() - t0
  # load uf.pkl
  uf_path = os.path.join(td_out, "uf.pkl")
  pred: Dict[str, str] = {}
  if os.path.exists(uf_path):
    with open(uf_path, "rb") as f:
      uf = pickle.load(f)  # nosec
    # convert UF to pred cluster ids by parent
    parent = uf.parent if hasattr(uf, "parent") else {}
    for i in range(len(texts)):
      root = uf.find(i) if hasattr(uf, "find") else parent.get(i, i)
      pred[str(i)] = str(root)
  else:
    # fallback: identity clusters
    for i in range(len(texts)):
      pred[str(i)] = str(i)
  doc_ids = [str(i) for i in range(len(texts))]
  core_ids = [str(c) if c is not None else None for c in ds["core_id"]]
  truth = build_truth(doc_ids, core_ids)
  metrics = _pairwise_metrics(truth, {doc_ids[i]: pred[str(i)] for i in range(len(texts))})
  metrics["seconds"] = secs
  # also text-dedup-style metrics
  labels = {}
  for cid, dups in zip(core_ids, ds["labelled_duplicates"]):
    if cid is None:
      continue
    lab = set(str(x) for x in (dups or []))
    labels[str(cid)] = lab
  cluster_to_indices: Dict[str, List[int]] = defaultdict(list)
  for i in range(len(texts)):
    cluster_to_indices[pred[str(i)]].append(i)
  total_prec = total_rec = 0.0
  total = 0
  for i in range(len(texts)):
    cid = core_ids[i]
    if cid is None:
      continue
    true_set = labels.get(str(cid), set())
    neigh = set()
    for j in cluster_to_indices[pred[str(i)]]:
      if j == i:
        continue
      if core_ids[j] is not None:
        neigh.add(str(core_ids[j]))
    if len(true_set) == 0 and len(neigh) == 0:
      pr = rc = 1.0
    else:
      inter = len(true_set & neigh)
      pr = inter / max(1, len(neigh))
      rc = inter / max(1, len(true_set))
    total_prec += pr; total_rec += rc; total += 1
  if total > 0:
    td_prec = total_prec / total; td_rec = total_rec / total
    td_f1 = (2 * td_prec * td_rec / (td_prec + td_rec)) if (td_prec + td_rec) > 0 else 0.0
  else:
    td_prec = td_rec = td_f1 = 0.0
  out_path = os.path.join(out_dir, "text_dedup_minhash_core.json")
  with open(out_path, "w") as f:
    json.dump({"text_dedup_minhash": metrics, "text_dedup_minhash_doc_level": {"precision": td_prec, "recall": td_rec, "f1": td_f1}}, f, indent=2)
  return metrics


def run_stillwater_minhash_params(out_dir: str, *, num_perm: int, ngram: int, threshold: float, min_token_len: int = 1, prune_type: str = "tfidf", prune_threshold: float = 0.7, token_hash: str = "sha1", use_vectorized: bool = True):
  os.makedirs(out_dir, exist_ok=True)
  ds = load_dataset("pinecone/core-2020-05-10-deduplication", split="train")
  texts = [(t or "") + " " + (a or "") for t, a in zip(ds["processed_title"], ds["processed_abstract"])]

  # Save to parquet for stillwater input
  import pandas as pd
  import pyarrow as pa
  import pyarrow.parquet as pq
  df_pd = pd.DataFrame({"doc_id": [str(i) for i in range(len(texts))], "text_raw": texts})
  input_dir = os.path.join(out_dir, "stw_input")
  os.makedirs(input_dir, exist_ok=True)
  pq.write_table(pa.Table.from_pandas(df_pd, preserve_index=False), os.path.join(input_dir, "data.parquet"))

  cfg = stw_load_config(None)
  cfg.dedup.minhash.n_hashes = num_perm
  cfg.dedup.minhash.ngram = ngram
  cfg.dedup.minhash.jaccard_min = threshold
  cfg.dedup.minhash.min_token_len = min_token_len
  cfg.dedup.minhash.prune_type = prune_type
  cfg.dedup.minhash.prune_threshold = prune_threshold
  cfg.dedup.minhash.token_hash = token_hash
  cfg.dedup.minhash.use_vectorized = use_vectorized

  sp = stws.init(ignore_reinit_error=True)
  out_dir_sw = os.path.join(out_dir, "stw_minhash_output")
  t0 = time.time()
  stw_dedup_minhash.run(sp, input_dir, out_dir_sw, cfg)
  secs = time.time() - t0

  # Compaction and snapshot
  compacted = compact_parquet(out_dir_sw, None, target_mb=256)
  snapshot_dir(compacted)
  vacuum_dir(out_dir_sw)
  # Load results
  pattern, recursive = parquet_glob(compacted)
  df_sw = sp.read_parquet(pattern, recursive=recursive).to_arrow().to_pandas()
  # Build doc->cluster mapping
  pred_clusters = {}
  for _, row in df_sw.iterrows():
    pred_clusters[str(row.get("doc_id"))] = str(row.get("cluster_id"))
  # fill singletons
  for i in range(len(texts)):
    key = str(i)
    if key not in pred_clusters:
      pred_clusters[key] = key

  # truth
  doc_ids = [str(i) for i in range(len(texts))]
  core_ids = [str(c) if c is not None else None for c in ds["core_id"]]
  truth = build_truth(doc_ids, core_ids)
  metrics = _pairwise_metrics(truth, {doc_ids[i]: pred_clusters[str(i)] for i in range(len(texts))})
  metrics["seconds"] = secs
  # text-dedup-style
  labels = {}
  for cid, dups in zip(core_ids, ds["labelled_duplicates"]):
    if cid is None:
      continue
    labels[str(cid)] = set(str(x) for x in (dups or []))
  from collections import defaultdict as _dd
  cluster_to_indices: Dict[str, List[int]] = _dd(list)
  for i in range(len(texts)):
    cluster_to_indices[pred_clusters[str(i)]].append(i)
  tot_p = tot_r = 0.0
  tot = 0
  for i in range(len(texts)):
    cid = core_ids[i]
    if cid is None:
      continue
    true_set = labels.get(str(cid), set())
    neigh = set()
    for j in cluster_to_indices[pred_clusters[str(i)]]:
      if j == i:
        continue
      if core_ids[j] is not None:
        neigh.add(str(core_ids[j]))
    if len(true_set) == 0 and len(neigh) == 0:
      pr = rc = 1.0
    else:
      inter = len(true_set & neigh)
      pr = inter / max(1, len(neigh))
      rc = inter / max(1, len(true_set))
    tot_p += pr; tot_r += rc; tot += 1
  td_prec = tot_p / tot if tot else 0.0
  td_rec = tot_r / tot if tot else 0.0
  td_f1 = (2 * td_prec * td_rec / (td_prec + td_rec)) if (td_prec + td_rec) > 0 else 0.0

  out_path = os.path.join(out_dir, "stw_minhash_params.json")
  with open(out_path, "w") as f:
    json.dump({
      "params": {
        "num_perm": num_perm,
        "ngram": ngram,
        "threshold": threshold,
        "min_token_len": min_token_len,
        "prune_type": prune_type,
        "prune_threshold": prune_threshold,
        "token_hash": token_hash,
        "use_vectorized": use_vectorized,
      },
      "metrics": {**metrics, "td_precision": td_prec, "td_recall": td_rec, "td_f1": td_f1}
    }, f, indent=2)
  return {**metrics, "td_precision": td_prec, "td_recall": td_rec, "td_f1": td_f1}


def run_param_grid(out_dir: str):
  os.makedirs(out_dir, exist_ok=True)
  grid = []
  for ngram in (3, 5, 7):
    for num_perm in (128, 256, 512):
      for jmin in (0.75, 0.8, 0.85):
        for prune_type, thresholds in (("tfidf", (0.65, 0.7, 0.75)), ("edit", (0.9, 0.95))):
          for pth in thresholds:
            grid.append(dict(ngram=ngram, num_perm=num_perm, jmin=jmin, prune_type=prune_type, prune_threshold=pth))
  results = []
  for i, g in enumerate(grid):
    out = os.path.join(out_dir, f"grid_{i}_ng{g['ngram']}_np{g['num_perm']}_t{g['jmin']}_{g['prune_type']}{g['prune_threshold']}.json")
    res = run_core_bench(out_json=out, num_perm=g['num_perm'], ngram=g['ngram'], n_bands=0, jmin=g['jmin'], min_token_len=1, prune_type=g['prune_type'], prune_threshold=g['prune_threshold'])
    results.append({"idx": i, **g, **res})
  # pick best by td_f1
  best = max(results, key=lambda x: x.get('td_f1', 0.0)) if results else None
  with open(os.path.join(out_dir, "grid_summary.json"), "w") as f:
    json.dump({"best": best, "results": results}, f, indent=2)
  return best, results


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("--out_json", required=True)
  ap.add_argument("--suite", action="store_true")
  ap.add_argument("--num_perm", type=int, default=128)
  ap.add_argument("--ngram", type=int, default=5)
  ap.add_argument("--n_bands", type=int, default=32)
  ap.add_argument("--jaccard_min", type=float, default=0.8)
  args = ap.parse_args()
  if args.suite:
    res = run_core_suite(os.path.dirname(args.out_json) or ".")
    print(json.dumps(res, indent=2))
  else:
    m = run_core_bench(args.out_json, num_perm=args.num_perm, ngram=args.ngram, n_bands=args.n_bands, jmin=args.jaccard_min)
    print(json.dumps(m, indent=2))


if __name__ == "__main__":
  main()


