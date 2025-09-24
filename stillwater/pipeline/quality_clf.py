from __future__ import annotations

import os
from typing import Optional

import pyarrow as pa

from ..utils import parquet_glob


def _score(batch: pa.Table) -> pa.Table:
  text_col = "text_redacted" if "text_redacted" in batch.column_names else ("text_norm" if "text_norm" in batch.column_names else "text_raw")
  texts = batch[text_col].to_pylist()
  rules_pass = batch["rules_pass"].to_pylist() if "rules_pass" in batch.column_names else [True] * len(texts)
  scores = []
  for t, rp in zip(texts, rules_pass):
    n = len((t or "").split())
    base = 0.5 + min(0.5, n / 2000.0)
    scores.append(base if rp else base * 0.7)
  out = batch.append_column("quality_score", pa.array(scores))
  out = out.append_column("quality_label", pa.array(["keep" if s >= 0.6 else "drop" for s in scores]))
  return out


def run(sp, input_path: Optional[str], output_path: str, cfg, dry_run: bool = False, resume: bool = False):
  os.makedirs(output_path, exist_ok=True)
  pattern, recursive = parquet_glob(input_path)
  df = sp.read_parquet(pattern, recursive=recursive)
  df = df.map_batches(_score, batch_size=65536)
  df = df.filter("quality_score >= 0.6")
  if dry_run:
    return output_path
  df.write_parquet(output_path)
  return output_path
