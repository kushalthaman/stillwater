from __future__ import annotations

import glob
import os
import shutil
from typing import Optional

import pyarrow as pa
import pyarrow.parquet as pq


def compact_parquet(input_dir: str, output_dir: Optional[str] = None, *, target_mb: int = 512):
  os.makedirs(input_dir, exist_ok=True)
  files = sorted(glob.glob(os.path.join(input_dir, "**", "*.parquet"), recursive=True))
  if not files:
    return input_dir
  out = output_dir or os.path.join(os.path.dirname(input_dir), os.path.basename(input_dir) + "_compact")
  os.makedirs(out, exist_ok=True)
  batches = []
  size_acc = 0
  part_idx = 0
  for f in files:
    try:
      st = os.stat(f)
      size_acc += st.st_size
      batches.append(pq.read_table(f))
      if size_acc >= target_mb * 1024 * 1024:
        pq.write_table(
          pa.concat_tables(batches, promote=True),
          os.path.join(out, f"part-{part_idx:05d}.parquet"),
          compression="zstd",
          use_dictionary=True,
          write_statistics=True,
          data_page_size=1 << 20,
          use_byte_stream_split=True,
        )
        batches = []
        size_acc = 0
        part_idx += 1
    except Exception:
      continue
  if batches:
    pq.write_table(
      pa.concat_tables(batches, promote=True),
      os.path.join(out, f"part-{part_idx:05d}.parquet"),
      compression="zstd",
      use_dictionary=True,
      write_statistics=True,
      data_page_size=1 << 20,
      use_byte_stream_split=True,
    )
  return out


def vacuum_dir(path: str, *, remove_empty_dirs: bool = True):
  for root, dirs, files in os.walk(path, topdown=False):
    for name in files:
      if name.startswith("._") or name.endswith(".crc"):
        try:
          os.remove(os.path.join(root, name))
        except Exception:
          pass
    if remove_empty_dirs and not os.listdir(root):
      try:
        os.rmdir(root)
      except Exception:
        pass


def snapshot_dir(path: str, target_root: Optional[str] = None) -> str:
  base = os.path.basename(path.rstrip("/"))
  target_root = target_root or os.path.join(os.path.dirname(path), "_snapshots")
  os.makedirs(target_root, exist_ok=True)
  snap = os.path.join(target_root, base)
  if os.path.exists(snap):
    i = 1
    while os.path.exists(f"{snap}.{i}"):
      i += 1
    snap = f"{snap}.{i}"
  shutil.copytree(path, snap)
  return snap


