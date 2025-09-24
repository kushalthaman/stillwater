from __future__ import annotations

import os
from typing import Optional

import langid
import pyarrow as pa

from ..utils import parquet_glob


def _lid_batch(batch: pa.Table) -> pa.Table:
  text_col = "text_norm" if "text_norm" in batch.column_names else "text_raw"
  texts = batch[text_col].to_pylist()
  langs, scores = [], []
  for t in texts:
    if not t:
      langs.append("unk"); scores.append(0.0); continue
    lang, _ = langid.classify(t)
    langs.append(lang)
    scores.append(1.0)  # treat as confident for MVP
  out = batch.append_column("lang", pa.array(langs))
  out = out.append_column("lang_score", pa.array(scores))
  return out


def run(sp, input_path: Optional[str], output_path: str, cfg, dry_run: bool = False, resume: bool = False):
  os.makedirs(output_path, exist_ok=True)
  pattern, recursive = parquet_glob(input_path)
  df = sp.read_parquet(pattern, recursive=recursive)
  df = df.map_batches(_lid_batch, batch_size=65536)
  keep_langs = cfg.filters.languages if getattr(cfg, 'filters', None) else ["en"]
  min_score = cfg.filters.lid_min_score if getattr(cfg, 'filters', None) else 0.0
  df = df.filter(f"lang in ({', '.join(map(lambda s: repr(s), keep_langs))}) and lang_score >= {min_score}")
  if dry_run:
    return output_path
  df.write_parquet(output_path)
  return output_path
