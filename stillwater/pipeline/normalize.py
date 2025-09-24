from __future__ import annotations

import os
from typing import Optional

import pyarrow as pa

from ..utils import normalize_text, parquet_glob


def _apply(batch: pa.Table) -> pa.Table:
  cols = batch.column_names
  text_col = "text_raw" if "text_raw" in cols else "text"
  text_vals = batch[text_col].to_pylist()
  norm_vals = [normalize_text(t or "") for t in text_vals]
  out = batch.append_column("text_norm", pa.array(norm_vals)) if "text_norm" not in cols else batch.set_column(cols.index("text_norm"), "text_norm", pa.array(norm_vals))
  return out


def run(sp, input_path: Optional[str], output_path: str, cfg, dry_run: bool = False, resume: bool = False):
  os.makedirs(output_path, exist_ok=True)
  pattern, recursive = parquet_glob(input_path)
  df = sp.read_parquet(pattern, recursive=recursive)
  df = df.map_batches(_apply, batch_size=65536)
  if dry_run:
    return output_path
  df.write_parquet(output_path)
  return output_path
