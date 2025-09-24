from __future__ import annotations

import hashlib
import os
from typing import Optional, List, Tuple

import pyarrow as pa
from datasketch import MinHash

from ..utils import parquet_glob
import re
import hashlib as _hashlib
from ..smallpond_nodes.minhash import minhash_lsh

# Tokenization parity with text-dedup
NON_ALPHA = re.compile(r"\W", re.UNICODE)

# Vectorized hashing (MinHash via universal hashing)
_PRIME_61 = (1 << 61) - 1
_SEED = 42
_A_CACHE: dict[int, "object"] = {}
_B_CACHE: dict[int, "object"] = {}


def _select_texts(batch: pa.Table) -> list[str]:
  for name in ("text_redacted", "text_norm", "text_raw", "text"):
    if name in batch.column_names:
      vals = batch[name].to_pylist()
      # coerce non-strings to empty string
      return [v if isinstance(v, str) else (v.as_py() if hasattr(v, "as_py") and isinstance(v.as_py(), str) else "") for v in vals]
  # fallback: no text column; return empty strings of length
  return ["" for _ in range(batch.num_rows)]


def _td_tokens(text: str, min_token_len: int = 1) -> List[str]:
  if not text:
    return []
  toks = [t for t in NON_ALPHA.split(text.lower()) if len(t) >= min_token_len]
  return toks


def _token_ngrams(text: str, n: int = 5, min_token_len: int = 1):
  toks = _td_tokens(text or "", min_token_len=min_token_len)
  for i in range(max(0, len(toks) - n + 1)):
    yield " ".join(toks[i:i+n])


def _minhash_sig(text: str, num_perm: int = 128, ngram: int = 5, *, min_token_len: int = 1, use_vectorized: bool = True, token_hash: str = "sha1") -> list[int]:
  if use_vectorized:
    try:
      import numpy as np  # type: ignore
    except Exception:
      use_vectorized = False
  if use_vectorized:
    # Vectorized MinHash over shingle hash values
    try:
      import numpy as np  # type: ignore
    except Exception:
      np = None  # type: ignore
    shingles = list(_token_ngrams(text, n=ngram, min_token_len=min_token_len))
    if not shingles:
      return [0] * num_perm
    if token_hash == "xxh3":
      try:
        from xxhash import xxh3_64_intdigest  # type: ignore
        hvals = np.fromiter((xxh3_64_intdigest(s.encode("utf-8")) for s in shingles), dtype=np.uint64)
      except Exception:
        hvals = np.fromiter((int.from_bytes(_hashlib.sha1(s.encode("utf-8")).digest()[:8], "little") for s in shingles), dtype=np.uint64)
    else:
      hvals = np.fromiter((int.from_bytes(_hashlib.sha1(s.encode("utf-8")).digest()[:8], "little") for s in shingles), dtype=np.uint64)
    a = _A_CACHE.get(num_perm)
    b = _B_CACHE.get(num_perm)
    if a is None or b is None:
      rng = np.random.RandomState(_SEED)
      a = rng.randint(1, _PRIME_61, size=num_perm, dtype=np.uint64)
      b = rng.randint(0, _PRIME_61, size=num_perm, dtype=np.uint64)
      _A_CACHE[num_perm] = a
      _B_CACHE[num_perm] = b
    ax = (a[:, None] * hvals[None, :]) % np.uint64(_PRIME_61)
    vals = (ax + b[:, None]) % np.uint64(_PRIME_61)
    sig = vals.min(axis=1)
    return [int(x) for x in sig.tolist()]
  # Fallback to datasketch MinHash
  mh = MinHash(num_perm=num_perm)
  data = [ng.encode("utf-8") for ng in _token_ngrams(text, n=ngram, min_token_len=min_token_len)]
  if data:
    try:
      mh.update_batch(data)  # type: ignore[attr-defined]
    except Exception:
      for d in data:
        mh.update(d)
  return list(mh.hashvalues)


def _optimal_params(num_perm: int, threshold: float) -> Tuple[int, int]:
  try:
    from text_dedup.minhash import optimal_param  # type: ignore
    b, r = optimal_param(num_perm=num_perm, threshold=threshold)
    return int(b), int(r)
  except Exception:
    r = max(1, min(8, num_perm // 16))
    b = max(1, num_perm // r)
    return b, r


def _batch_sig(batch: pa.Table, num_perm: int, ngram: int, *, min_token_len: int, use_vectorized: bool, token_hash: str, threshold: float) -> pa.Table:
  texts = _select_texts(batch)
  sigs = [_minhash_sig(t or "", num_perm=num_perm, ngram=ngram, min_token_len=min_token_len, use_vectorized=use_vectorized, token_hash=token_hash) for t in texts]
  out = batch.append_column("signature", pa.array(sigs))
  # LSH band keys (prefix of size r from optimal params)
  b, r = _optimal_params(num_perm, threshold)
  band_keys = []
  for sig in sigs:
    if not sig:
      band_keys.append("0" * 16)
      continue
    part = sig[:r]
    h = _hashlib.sha1(str(part).encode("utf-8")).hexdigest()[:16]
    band_keys.append(h)
  out = out.append_column("band_key", pa.array(band_keys))
  return out


def _jaccard(a: set, b: set) -> float:
  if not a and not b:
    return 1.0
  if not a or not b:
    return 0.0
  return len(a & b) / len(a | b)


def _candidate_batch(batch: pa.Table, ngram: int, jaccard_min: float, *, min_token_len: int, prune_type: str, prune_threshold: float) -> pa.Table:
  texts = _select_texts(batch)
  if "doc_id" in batch.column_names:
    ids = batch["doc_id"].to_pylist()
  else:
    ids = list(range(len(texts)))
  toks = [set(_token_ngrams(t or "", n=ngram, min_token_len=min_token_len)) for t in texts]
  # Optional TF-IDF weighting within batch for prune_type=="tfidf"
  if prune_type == "tfidf":
    from collections import Counter
    import math
    df_counts = Counter()
    for s in toks:
      df_counts.update(s)
    N = float(len(toks)) if len(toks) > 0 else 1.0
    idf = {t: (1.0 + math.log((N + 1.0) / (df_counts[t] + 1.0))) for t in df_counts}
    norms = []
    for s in toks:
      ss = 0.0
      for t in s:
        w = idf.get(t, 0.0)
        ss += w * w
      norms.append(math.sqrt(ss) if ss > 0 else 1.0)
  kept = []
  cluster = []
  for i in range(len(texts)):
    keep = True
    cid = ids[i]
    for j in range(i):
      if not kept[j]:
        continue
      sim = _jaccard(toks[i], toks[j])
      if sim >= jaccard_min:
        if prune_type == "none":
          keep = False
          cid = ids[j]
          break
        elif prune_type == "edit":
          try:
            from rapidfuzz import fuzz  # type: ignore
            score = fuzz.token_set_ratio(texts[i] or "", texts[j] or "") / 100.0
          except Exception:
            score = 1.0
          if score >= prune_threshold:
            keep = False
            cid = ids[j]
            break
        elif prune_type == "jaccard":
          if sim >= prune_threshold:
            keep = False
            cid = ids[j]
            break
        elif prune_type == "tfidf":
          # Cosine on IDF-weighted set vectors
          inter = toks[i] & toks[j]
          dot = 0.0
          for t in inter:
            w = idf.get(t, 0.0)
            dot += w * w
          sim_c = dot / (norms[i] * norms[j]) if norms[i] > 0 and norms[j] > 0 else 0.0
          if sim_c >= prune_threshold:
            keep = False
            cid = ids[j]
            break
    kept.append(keep)
    cluster.append(str(cid))
  out = batch
  out = out.append_column("cluster_id", pa.array(cluster))
  out = out.append_column("dup_type", pa.array(["near"] * len(kept)))
  if "kept" in out.column_names:
    idx = out.column_names.index("kept")
    out = out.set_column(idx, "kept", pa.array(kept))
  else:
    out = out.append_column("kept", pa.array(kept))
  # filter to kept rows in-batch to avoid SQL filter over empty partitions and duplicated schema
  # Optionally emit all rows (including duplicates) for evaluation
  if not getattr(_candidate_batch, "_emit_all", False):
    out = out.filter(pa.array(kept))
  return out


def run(sp, input_path: Optional[str], output_path: str, cfg, dry_run: bool = False, resume: bool = False):
  if not input_path:
    return output_path
  os.makedirs(output_path, exist_ok=True)
  pattern, recursive = parquet_glob(input_path)
  df = sp.read_parquet(pattern, recursive=recursive)
  num_perm = int(cfg.dedup.minhash.n_hashes)
  ngram = int(cfg.dedup.minhash.ngram)
  jmin = float(cfg.dedup.minhash.jaccard_min)
  min_token_len = int(getattr(cfg.dedup.minhash, "min_token_len", 1))
  use_vectorized = bool(getattr(cfg.dedup.minhash, "use_vectorized", True))
  token_hash = str(getattr(cfg.dedup.minhash, "token_hash", "sha1"))
  prune_type = str(getattr(cfg.dedup.minhash, "prune_type", "edit"))
  prune_threshold = float(getattr(cfg.dedup.minhash, "prune_threshold", 0.85))
  emit_all = bool(getattr(cfg.dedup.minhash, "emit_all", False))
  emit_edges = bool(getattr(cfg.dedup.minhash, "emit_edges", False))
  max_band_group = int(getattr(cfg.dedup.minhash, "max_band_group", 2000))
  # banding parameters
  b, r = _optimal_params(num_perm, jmin)
  n_bands_cfg = int(getattr(cfg.dedup.minhash, "n_bands", b))
  n_bands = max(1, n_bands_cfg)
  # Set flag for candidate batch to optionally keep duplicates for evaluation
  setattr(_candidate_batch, "_emit_all", emit_all)
  df = minhash_lsh(
    df,
    num_perm=num_perm,
    n_bands=n_bands,
    ngram=ngram,
    batch_sig=lambda bth: _batch_sig(bth, num_perm=num_perm, ngram=ngram, min_token_len=min_token_len, use_vectorized=use_vectorized, token_hash=token_hash, threshold=jmin),
    batch_match=lambda bth: _candidate_batch(bth, ngram=ngram, jaccard_min=jmin, min_token_len=min_token_len, prune_type=prune_type, prune_threshold=prune_threshold),
    max_band_group=max_band_group,
    emit_edges=emit_edges,
  )
  if dry_run:
    return output_path
  df.write_parquet(output_path)
  return output_path
