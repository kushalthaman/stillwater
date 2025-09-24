from __future__ import annotations

import math
import os
from typing import Optional, Iterable, Tuple

import pyarrow as pa
import pyarrow.parquet as pq

from ..metrics import Metrics, StageTimer
from ..utils import parquet_glob, stable_hash_str


class BloomFilter:
  def __init__(self, capacity: int, error_rate: float = 1e-5):
    self.capacity = max(1, int(capacity))
    self.error_rate = float(error_rate)
    m = -int(math.ceil(self.capacity * math.log(self.error_rate) / (math.log(2) ** 2)))
    k = max(1, int(round((m / self.capacity) * math.log(2))))
    self.m_bits = max(8, m)
    self.k_hashes = k
    self.bitarray = bytearray((self.m_bits + 7) // 8)
    self.count_set = 0

  def _double_hash(self, key_bytes: bytes) -> Tuple[int, int]:
    # derive two 64-bit ints from sha1 hex digest to avoid external deps
    d = stable_hash_str(key_bytes.decode('utf-8', 'ignore'))
    # split hex into two 64-bit chunks
    h1 = int(d[:16], 16)
    h2 = int(d[16:32], 16)
    if h2 == 0:
      h2 = 0x9e3779b97f4a7c15  # golden ratio constant to ensure movement
    return h1, h2

  def _set_bit(self, idx: int):
    byte = idx >> 3
    mask = 1 << (idx & 7)
    if not (self.bitarray[byte] & mask):
      self.bitarray[byte] |= mask
      self.count_set += 1

  def _test_bit(self, idx: int) -> bool:
    byte = idx >> 3
    mask = 1 << (idx & 7)
    return (self.bitarray[byte] & mask) != 0

  def add(self, key_bytes: bytes) -> bool:
    """Add key and return True if this was a new key (i.e., likely not present)."""
    h1, h2 = self._double_hash(key_bytes)
    seen_all = True
    for i in range(self.k_hashes):
      idx = (h1 + i * h2) % self.m_bits
      if not self._test_bit(idx):
        seen_all = False
        self._set_bit(idx)
    return not seen_all


def _iter_parquet_batches(pattern: str, recursive: bool, batch_size: int = 8192) -> Iterable[pa.Table]:
  import glob
  files = sorted(glob.glob(pattern, recursive=recursive))
  for f in files:
    try:
      for batch in pq.ParquetFile(f).iter_batches(batch_size=batch_size):
        yield pa.Table.from_batches([batch])
    except Exception:
      continue


def _infer_capacity(input_path: str) -> int:
  # Best-effort: use Parquet row group metadata to estimate rows
  try:
    from smallpond.logical.dataset import ParquetDataSet
    ds = ParquetDataSet([os.path.join(input_path, "**", "*.parquet")], recursive=True)
    return max(1, int(ds.num_rows))
  except Exception:
    return 1_000_000


def _key_bytes(batch: pa.Table, key_column: str) -> Iterable[bytes]:
  col = key_column
  if col not in batch.column_names:
    # fallback selection by preference
    for c in ("text_redacted", "text_norm", "text_raw"):
      if c in batch.column_names:
        col = c
        break
  vals = batch[col].to_pylist()
  for v in vals:
    s = v or ""
    # pre-hash to fixed width to reduce bloom hashing cost
    yield stable_hash_str(str(s)).encode("utf-8")


def run(sp, input_path: Optional[str], output_path: str, cfg, dry_run: bool = False, resume: bool = False):
  os.makedirs(output_path, exist_ok=True)
  metrics = Metrics(stage="bloom_filter", output_dir=output_path)

  key_col = getattr(getattr(cfg, 'bloom', object()), 'key_column', 'text_raw')
  err = float(getattr(getattr(cfg, 'bloom', object()), 'error_rate', 1e-5))
  capacity = getattr(getattr(cfg, 'bloom', object()), 'capacity', None)
  write_removed = bool(getattr(getattr(cfg, 'bloom', object()), 'write_removed', False))

  pattern, recursive = parquet_glob(input_path)
  if capacity is None:
    capacity = _infer_capacity(input_path or ".")

  bloom = BloomFilter(capacity=capacity, error_rate=err)

  kept_writer: Optional[pq.ParquetWriter] = None
  removed_writer: Optional[pq.ParquetWriter] = None
  kept_rows = 0
  removed_rows = 0

  with StageTimer(metrics, "bloom_time_s"):
    for t in _iter_parquet_batches(pattern, recursive, batch_size=16384):
      keys = list(_key_bytes(t, key_col))
      mask = []
      for kb in keys:
        is_new = bloom.add(kb)
        mask.append(is_new)
      import pyarrow.compute as pc
      mask_arr = pa.array(mask)
      kept_tbl = t.filter(mask_arr)
      if kept_tbl.num_rows:
        if kept_writer is None:
          kept_writer = pq.ParquetWriter(os.path.join(output_path, "part-00000.parquet"), kept_tbl.schema)
        kept_writer.write_table(kept_tbl)
        kept_rows += kept_tbl.num_rows
      if write_removed:
        removed_tbl = t.filter(pc.invert(mask_arr))
        if removed_tbl.num_rows:
          if removed_writer is None:
            rm_dir = os.path.join(output_path, "_removed")
            os.makedirs(rm_dir, exist_ok=True)
            removed_writer = pq.ParquetWriter(os.path.join(rm_dir, "part-00000.parquet"), removed_tbl.schema)
          removed_writer.write_table(removed_tbl)
          removed_rows += removed_tbl.num_rows

  if kept_writer is not None:
    kept_writer.close()
  if removed_writer is not None:
    removed_writer.close()

  metrics.set("kept_rows", float(kept_rows))
  metrics.set("removed_rows", float(removed_rows))
  metrics.set("bits", float(bloom.m_bits))
  metrics.set("hashes", float(bloom.k_hashes))
  metrics.set("bits_set", float(bloom.count_set))
  metrics.write()

  return output_path


