from __future__ import annotations

import os
from typing import Optional, List

import pyarrow as pa

from ..utils import parquet_glob
import math
import re


RULE_COLS = [
  "qr_len_ok",
  "qr_mean_word_len_ok",
  "qr_ellipsis_line_pct_ok",
  "qr_alpha_word_ratio_ok",
  "qr_stopword_ratio_ok",
  "qr_symbol_ratio_ok",
  "qr_repetition_ok",
  "qr_entropy_ok",
  "qr_url_ratio_ok",
]


def _stopword_ratio(text: str, stop: List[str]) -> float:
  words = [w for w in (text or "").lower().split() if w]
  if not words:
    return 0.0
  s = sum(1 for w in words if w in stop)
  return s / len(words)


def _symbol_ratio(text: str) -> float:
  t = text or ""
  if not t:
    return 0.0
  sym = sum(1 for ch in t if not (ch.isalnum() or ch.isspace()))
  return sym / len(t)


def _repetition_ratio(text: str, n: int = 3) -> float:
  words = (text or "").split()
  if len(words) < n:
    return 0.0
  grams = [tuple(words[i:i+n]) for i in range(len(words)-n+1)]
  total = len(grams)
  unique = len(set(grams))
  return 0.0 if total == 0 else 1.0 - (unique / total)


def _entropy(text: str) -> float:
  t = text or ""
  if not t:
    return 0.0
  from collections import Counter
  c = Counter(t)
  n = float(len(t))
  return -sum((cnt/n) * math.log2(cnt/n) for cnt in c.values())


def _url_ratio(text: str) -> float:
  urls = re.findall(r"https?://\S+", text or "")
  tokens = max(1, len((text or "").split()))
  return len(urls) / tokens


def _compute(batch: pa.Table, cfg) -> pa.Table:
  text_col = "text_redacted" if "text_redacted" in batch.column_names else ("text_norm" if "text_norm" in batch.column_names else "text_raw")
  texts = batch[text_col].to_pylist()
  min_words = int(cfg.filters.gopher.get("min_words", 50))
  max_words = int(cfg.filters.gopher.get("max_words", 100000))
  mean_word_len_min, mean_word_len_max = cfg.filters.gopher.get("mean_word_len", [3, 10])
  ellipsis_line_pct_max = float(cfg.filters.gopher.get("ellipsis_line_pct_max", 0.3))
  stopwords: List[str] = cfg.filters.gopher.get("stopwords", ["the","is","in","and","to","of","a","for","on"])  # minimal default
  stop_ratio_max = float(cfg.filters.gopher.get("stopword_ratio_max", 0.9))
  symbol_ratio_max = float(cfg.filters.gopher.get("symbol_ratio_max", 0.5))
  repetition_max = float(cfg.filters.gopher.get("repetition_max", 0.7))
  entropy_min = float(cfg.filters.gopher.get("entropy_min", 2.0))
  url_ratio_max = float(cfg.filters.gopher.get("url_ratio_max", 0.2))

  cols = {k: [] for k in RULE_COLS}
  keep = []
  reasons = []
  for t in texts:
    words = (t or "").split()
    n = len(words)
    qr_len_ok = (n >= min_words) and (n <= max_words)
    mean_len = (sum(len(w) for w in words) / n) if n else 0.0
    qr_mean_word_len_ok = (mean_len >= mean_word_len_min) and (mean_len <= mean_word_len_max)
    lines = (t or "").splitlines()
    ellipsis_lines = sum(1 for ln in lines if "..." in ln)
    ellipsis_pct = (ellipsis_lines / len(lines)) if lines else 0.0
    qr_ellipsis_line_pct_ok = ellipsis_pct <= ellipsis_line_pct_max
    alpha_ratio = (sum(ch.isalpha() for ch in t or "") / max(1, len(t or "")))
    qr_alpha_word_ratio_ok = alpha_ratio >= 0.5
    qr_stopword_ratio_ok = (_stopword_ratio(t, stopwords) <= stop_ratio_max)
    qr_symbol_ratio_ok = (_symbol_ratio(t) <= symbol_ratio_max)
    qr_repetition_ok = (_repetition_ratio(t, 3) <= repetition_max)
    qr_entropy_ok = (_entropy(t) >= entropy_min)
    qr_url_ratio_ok = (_url_ratio(t) <= url_ratio_max)

    cols["qr_len_ok"].append(qr_len_ok)
    cols["qr_mean_word_len_ok"].append(qr_mean_word_len_ok)
    cols["qr_ellipsis_line_pct_ok"].append(qr_ellipsis_line_pct_ok)
    cols["qr_alpha_word_ratio_ok"].append(qr_alpha_word_ratio_ok)
    cols["qr_stopword_ratio_ok"].append(qr_stopword_ratio_ok)
    cols["qr_symbol_ratio_ok"].append(qr_symbol_ratio_ok)
    cols["qr_repetition_ok"].append(qr_repetition_ok)
    cols["qr_entropy_ok"].append(qr_entropy_ok)
    cols["qr_url_ratio_ok"].append(qr_url_ratio_ok)
    ok = all([
      qr_len_ok, qr_mean_word_len_ok, qr_ellipsis_line_pct_ok, qr_alpha_word_ratio_ok,
      qr_stopword_ratio_ok, qr_symbol_ratio_ok, qr_repetition_ok, qr_entropy_ok, qr_url_ratio_ok,
    ])
    keep.append(ok)
    if ok:
      reasons.append([])
    else:
      flags = [qr_len_ok, qr_mean_word_len_ok, qr_ellipsis_line_pct_ok, qr_alpha_word_ratio_ok, qr_stopword_ratio_ok, qr_symbol_ratio_ok, qr_repetition_ok, qr_entropy_ok, qr_url_ratio_ok]
      reasons.append([k for k, v in zip(RULE_COLS, flags) if not v])

  out = batch
  for k in RULE_COLS:
    out = out.append_column(k, pa.array(cols[k]))
  out = out.append_column("rules_pass", pa.array(keep))
  out = out.append_column("rules_fail_codes", pa.array(reasons))
  return out


def run(sp, input_path: Optional[str], output_path: str, cfg, dry_run: bool = False, resume: bool = False):
  os.makedirs(output_path, exist_ok=True)
  pattern, recursive = parquet_glob(input_path)
  df = sp.read_parquet(pattern, recursive=recursive)
  df = df.map_batches(lambda b: _compute(b, cfg), batch_size=65536)
  df = df.filter("rules_pass = true")
  if dry_run:
    return output_path
  df.write_parquet(output_path)
  return output_path
