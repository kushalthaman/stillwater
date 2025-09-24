from __future__ import annotations

import os
from typing import Optional, List

import pyarrow as pa

from ..utils import parquet_glob
from ..metrics import Metrics, StageTimer


def _pack_tokens(tokens_list: List[List[int]], max_len: int) -> List[List[int]]:
  packed = []
  buf: List[int] = []
  for ids in sorted(tokens_list, key=len):
    if len(buf) + len(ids) <= max_len:
      buf.extend(ids)
    else:
      if buf:
        packed.append(buf)
      buf = ids[:]
  if buf:
    packed.append(buf)
  return packed


def _batch(batch: pa.Table, max_len: int) -> pa.Table:
  tokens_list = batch["tokens"].to_pylist()
  packed = _pack_tokens(tokens_list, max_len)
  # emit one row per packed sequence with simple schema
  return pa.table({
    "packed_tokens": pa.array(packed),
    "packed_len": pa.array([len(x) for x in packed]),
  })


def run(sp, input_path: Optional[str], output_path: str, cfg, dry_run: bool = False, resume: bool = False):
  os.makedirs(output_path, exist_ok=True)
  metrics = Metrics(stage="pack", output_dir=output_path)
  max_len = int(getattr(cfg.pack, 'max_seq_len', 2048))
  pattern, recursive = parquet_glob(input_path)
  df = sp.read_parquet(pattern, recursive=recursive)
  with StageTimer(metrics, "pack_time_s"):
    df = df.map_batches(lambda b: _batch(b, max_len), batch_size=4096)
    if dry_run:
      return output_path
    df.write_parquet(output_path)
  # write simple stats
  try:
    from smallpond.logical.dataset import ParquetDataSet
    rows = ParquetDataSet([os.path.join(output_path, "**", "*.parquet")], recursive=True).num_rows
    metrics.set("packed_rows", float(rows))
  except Exception:
    pass
  metrics.write()
  return output_path
