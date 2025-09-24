from __future__ import annotations

import os
from typing import Optional

import pyarrow as pa

from ..utils import stable_hash_str, parquet_glob
import re


def _canon_text(s: str, mode: str) -> str:
  t = s or ""
  if mode == "whitespace":
    return re.sub(r"\s+", " ", t).strip().lower()
  if mode == "alnum":
    return re.sub(r"[^a-z0-9]+", " ", t.lower()).strip()
  if mode == "punct_agnostic":
    try:
      return re.sub(r"[\p{P}\p{S}]+", " ", t, flags=re.UNICODE).lower().strip()
    except Exception:
      return re.sub(r"\W+", " ", t.lower()).strip()
  return t


def _line_stats(batch: pa.Table, canon_mode: str) -> pa.Table:
  text_col = "text_redacted" if "text_redacted" in batch.column_names else ("text_norm" if "text_norm" in batch.column_names else "text_raw")
  texts = batch[text_col].to_pylist()
  ratios = []
  hashes = []
  for t in texts:
    t0 = t or ""
    t = _canon_text(t0, canon_mode)
    lines = [ln.strip() for ln in t.splitlines() if ln.strip()]
    if not lines:
      ratios.append(1.0)
    else:
      uniq = len(set(lines))
      ratios.append(uniq / len(lines))
    hashes.append(stable_hash_str(t))
  out = batch.append_column("line_unique_ratio", pa.array(ratios))
  out = out.append_column("_doc_hash", pa.array(hashes))
  return out


def run(sp, input_path: Optional[str], output_path: str, cfg, dry_run: bool = False, resume: bool = False):
  os.makedirs(output_path, exist_ok=True)
  pattern, recursive = parquet_glob(input_path)
  df = sp.read_parquet(pattern, recursive=recursive)
  canon_mode = getattr(getattr(cfg, 'dedup', object()), 'canon_mode', 'whitespace')
  line_unique_min = float(getattr(getattr(cfg, 'dedup', object()), 'line_unique_min', 0.0))
  df = df.map_batches(lambda b: _line_stats(b, canon_mode), batch_size=65536)
  order_terms = []
  if "quality_score" in df.plan.__repr__():
    order_terms.append("quality_score desc")
  if "date" in df.plan.__repr__():
    order_terms.append("date desc")
  if "url" in df.plan.__repr__():
    order_terms.append("url asc")
  order_expr = ", ".join(order_terms) if order_terms else "_doc_hash"
  df = sp.partial_sql(
    f"select * from {{0}} qualify row_number() over (partition by _doc_hash order by {order_expr}) = 1",
    df,
  )
  if line_unique_min > 0:
    df = df.filter(f"line_unique_ratio >= {line_unique_min}")
  df = df.map("true as kept, 'exact' as dup_type, 'kept_best_in_hash' as dup_reason, cast(null as double) as jaccard, cast(null as double) as embed_sim")
  if dry_run:
    return output_path
  df.write_parquet(output_path)
  return output_path
