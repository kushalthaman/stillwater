from __future__ import annotations

import os
from typing import Optional, Dict

import pyarrow as pa

from ..utils import parquet_glob
import re
import hashlib


EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
PHONE_RE = re.compile(r"(?<!\d)(?:\+?\d{1,3}[\s-]?)?(?:\(?\d{3}\)?[\s-]?)\d{3}[\s-]?\d{4}(?!\d)")
IPV4_RE = re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b")
IPV6_RE = re.compile(r"\b([0-9a-f]{0,4}:){2,7}[0-9a-f]{0,4}\b", re.I)
CC_RE = re.compile(r"\b(?:\d[ -]*?){13,19}\b")
SSN_RE = re.compile(r"\b\d{3}-\d{2}-\d{4}\b")
IBAN_RE = re.compile(r"\b[A-Z]{2}\d{2}[A-Z0-9]{11,30}\b")
CRYPTO_RE = re.compile(r"\b(bc1|[13])[a-zA-HJ-NP-Z0-9]{25,39}\b")
API_KEY_RE = re.compile(r"\b(AIza[0-9A-Za-z\-_]{35}|sk-[A-Za-z0-9]{32,})\b")


def _luhn_ok(number: str) -> bool:
  digits = [int(d) for d in re.sub(r"\D", "", number)]
  if len(digits) < 13:
    return False
  s = 0
  alt = False
  for d in reversed(digits):
    if alt:
      d = d * 2
      if d > 9:
        d -= 9
    s += d
    alt = not alt
  return s % 10 == 0


def _mask(s: str) -> str:
  return re.sub(r"\S", "*", s)


def _hash(s: str) -> str:
  return hashlib.sha1((s or "").encode("utf-8")).hexdigest()


def _apply_policy(text: str, policy: str) -> str:
  if policy == "none":
    return text
  if policy == "mask":
    return _mask(text)
  if policy == "hash":
    return _hash(text)
  if policy == "drop":
    return ""
  return text


def _detect(text: str) -> Dict[str, int]:
  t = text or ""
  out = {
    "pii_email": len(EMAIL_RE.findall(t)),
    "pii_phone": len(PHONE_RE.findall(t)),
    "pii_ipv4": len(IPV4_RE.findall(t)),
    "pii_ipv6": len(IPV6_RE.findall(t)),
    "pii_credit_card": 0,
    "pii_ssn": len(SSN_RE.findall(t)),
    "pii_iban": len(IBAN_RE.findall(t)),
    "pii_crypto": len(CRYPTO_RE.findall(t)),
    "pii_api_keys": len(API_KEY_RE.findall(t)),
  }
  # credit card: regex candidate + luhn check
  for m in CC_RE.findall(t):
    if _luhn_ok(m):
      out["pii_credit_card"] += 1
  return out


def _redact_text(text: str, policy: str) -> str:
  if policy == "none":
    return text

  return _apply_policy(text or "", policy)


def _pii_batch(batch: pa.Table, policy: str) -> pa.Table:
  text_col = "text_norm" if "text_norm" in batch.column_names else "text_raw"
  texts = batch[text_col].to_pylist()
  cols: Dict[str, list] = {
    "pii_email": [], "pii_phone": [], "pii_ipv4": [], "pii_ipv6": [],
    "pii_credit_card": [], "pii_ssn": [], "pii_iban": [], "pii_crypto": [], "pii_api_keys": [],
  }
  reasons = []
  redacted = []
  for t in texts:
    d = _detect(t or "")
    for k in cols:
      cols[k].append(int(d[k]))
    hit = [k for k, v in d.items() if v > 0]
    reasons.append(hit)
    redacted.append(_redact_text(t or "", policy))
  out = batch
  for k, v in cols.items():
    out = out.append_column(k, pa.array(v))
  out = out.append_column("pii_reasons", pa.array(reasons))
  if policy != "none":
    if "text_redacted" in out.column_names:
      idx = out.column_names.index("text_redacted")
      out = out.set_column(idx, "text_redacted", pa.array(redacted))
    else:
      out = out.append_column("text_redacted", pa.array(redacted))
  return out


def run(sp, input_path: Optional[str], output_path: str, cfg, dry_run: bool = False, resume: bool = False):
  os.makedirs(output_path, exist_ok=True)
  policy = getattr(cfg.security, 'redact_policy', 'mask') if getattr(cfg, 'security', None) else 'none'
  pattern, recursive = parquet_glob(input_path)
  df = sp.read_parquet(pattern, recursive=recursive)
  df = df.map_batches(lambda b: _pii_batch(b, policy), batch_size=65536)
  if dry_run:
    return output_path
  df.write_parquet(output_path)
  return output_path
