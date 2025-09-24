from __future__ import annotations

import os
from typing import Optional

import pyarrow as pa

from ..utils import parquet_glob
from ..smallpond_nodes.simhash import simhash64, simhash128, band_keys, _bit_hamming


def _select_texts(batch: pa.Table) -> list[str]:
  for name in ("text_redacted", "text_norm", "text_raw", "text"):
    if name in batch.column_names:
      vals = batch[name].to_pylist()
      return [v if isinstance(v, str) else (v.as_py() if hasattr(v, "as_py") and isinstance(v.as_py(), str) else "") for v in vals]
  return ["" for _ in range(batch.num_rows)]


def _embed_batch(batch: pa.Table, ngram: int, f_bits: int, num_bands: int) -> pa.Table:
  texts = _select_texts(batch)
  if f_bits == 128:
    sigs = [simhash128(t or "", ngram=ngram) for t in texts]
  else:
    sigs = [simhash64(t or "", ngram=ngram, f_bits=f_bits) & 0xFFFFFFFFFFFFFFFF for t in texts]
  keys = [band_keys(sig, f_bits=f_bits, num_bands=num_bands) for sig in sigs]
  out = batch
  if f_bits == 128:
    out = out.append_column("simhash_hi", pa.array([(s >> 64) & 0xFFFFFFFFFFFFFFFF for s in sigs], type=pa.uint64()))
    out = out.append_column("simhash_lo", pa.array([s & 0xFFFFFFFFFFFFFFFF for s in sigs], type=pa.uint64()))
  else:
    out = out.append_column("simhash", pa.array(sigs, type=pa.uint64()))
  out = out.append_column("band_keys", pa.array(keys))
  return out


def _get_sig(batch: pa.Table, f_bits: int):
  if f_bits == 128:
    hi = batch["simhash_hi"].to_pylist()
    lo = batch["simhash_lo"].to_pylist()
    return [(int(hi[i]) << 64) | int(lo[i]) for i in range(len(hi))]
  return batch["simhash"].to_pylist()


def _cluster_batch(batch: pa.Table, bit_diff: int, f_bits: int, ngram: int) -> pa.Table:
  sigs = _get_sig(batch, f_bits)
  if "doc_id" in batch.column_names:
    ids = batch["doc_id"].to_pylist()
  else:
    ids = list(range(len(sigs)))
  kept = []
  leader = []
  for i in range(len(sigs)):
    keep = True
    lead = ids[i]
    for j in range(i):
      if not kept[j]:
        continue
      if _bit_hamming(sigs[i], sigs[j]) <= bit_diff:
        keep = False
        lead = ids[j]
        break
    kept.append(keep)
    leader.append(str(lead))
  out = batch
  out = out.append_column("cluster_id", pa.array(leader))
  if "kept" in out.column_names:
    idx = out.column_names.index("kept")
    out = out.set_column(idx, "kept", pa.array(kept))
  else:
    out = out.append_column("kept", pa.array(kept))
  out = out.filter(pa.array(kept))
  return out


def run(sp, input_path: Optional[str], output_path: str, cfg, dry_run: bool = False, resume: bool = False):
  if not input_path:
    return output_path
  os.makedirs(output_path, exist_ok=True)
  pattern, recursive = parquet_glob(input_path)
  df = sp.read_parquet(pattern, recursive=recursive)

  f_bits = int(getattr(cfg.dedup, "simhash_bits", 64))
  ngram = int(getattr(cfg.dedup, "simhash_ngram", 3))
  bit_diff = int(getattr(cfg.dedup, "simhash_bit_diff", 3))
  num_bands = max(bit_diff + 1, int(getattr(cfg.dedup, "simhash_bands", 4)))
  df = df.map_batches(lambda b: _embed_batch(b, ngram=ngram, f_bits=f_bits, num_bands=num_bands), batch_size=32768)

  df = df.flat_map(lambda row: [{**row, "band_key": k} for k in (row.get("band_keys") or [])])
  df = df.repartition(max(64, num_bands), hash_by="band_key")
  df = df.map_batches(lambda b: _cluster_batch(b, bit_diff=bit_diff, f_bits=f_bits, ngram=ngram), batch_size=32768)
  if dry_run:
    return output_path
  df.write_parquet(output_path)
  return output_path


