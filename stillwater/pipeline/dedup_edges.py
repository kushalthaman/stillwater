from __future__ import annotations

import os
from typing import Optional

import pyarrow as pa

from ..utils import parquet_glob
from ..smallpond_nodes.minhash import minhash_lsh
from .dedup_minhash import _batch_sig, _candidate_batch, _optimal_params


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
  max_band_group = int(getattr(cfg.dedup.minhash, "max_band_group", 2000))
  b, r = _optimal_params(num_perm, jmin)
  n_bands_cfg = int(getattr(cfg.dedup.minhash, "n_bands", b))
  n_bands = max(1, n_bands_cfg)

  # Generate edges per partition (band) for CC
  edges = minhash_lsh(
    df,
    num_perm=num_perm,
    n_bands=n_bands,
    ngram=ngram,
    batch_sig=lambda bth: _batch_sig(bth, num_perm=num_perm, ngram=ngram, min_token_len=min_token_len, use_vectorized=use_vectorized, token_hash=token_hash, threshold=jmin),
    batch_match=lambda bth: bth,  # no within-partition filtering; emit edges
    max_band_group=max_band_group,
    emit_edges=True,
  )
  if dry_run:
    return output_path
  edges.write_parquet(output_path)
  return output_path


