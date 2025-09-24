from __future__ import annotations

import hashlib
import json
import os
import re
import unicodedata
from dataclasses import dataclass
from typing import Dict, Optional, Tuple, List

from bs4 import BeautifulSoup
import tldextract
from charset_normalizer import from_bytes

EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
PHONE_RE = re.compile(r"(?<!\d)(?:\+?\d{1,3}[\s-]?)?(?:\(?\d{3}\)?[\s-]?)\d{3}[\s-]?\d{4}(?!\d)")
IPV4_RE = re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b")


@dataclass
class TextDoc:
  url: Optional[str]
  text: str


def url_to_domain(url: Optional[str]) -> Tuple[Optional[str], Optional[str]]:
  if not url:
    return None, None
  ext = tldextract.extract(url)
  domain = ".".join([p for p in [ext.domain, ext.suffix] if p]) or None
  tld = ext.suffix or None
  return domain, tld


def html_to_text(html: bytes | str) -> str:
  if isinstance(html, bytes):
    best = from_bytes(html).best()
    html = best.output() if best else html.decode("utf-8", "ignore")
  soup = BeautifulSoup(html, "lxml")
  for tag in soup(["script", "style", "noscript"]):
    tag.decompose()
  text = soup.get_text(" ")
  return text


def normalize_text(text: str, lowercase: bool = True) -> str:
  if text is None:
    return ""
  t = unicodedata.normalize("NFD", text)
  if lowercase:
    t = t.lower()
  t = re.sub(r"\s+", " ", t).strip()
  t = re.sub(r"[\u200B\u200C\u200D\u2060\uFEFF]", "", t)
  return t


def stable_hash_str(s: str, algo: str = "sha1") -> str:
  h = hashlib.new(algo)
  h.update(s.encode("utf-8"))
  return h.hexdigest()


def count_pii(text: str) -> Dict[str, int]:
  return {
    "pii_email": len(EMAIL_RE.findall(text or "")),
    "pii_phone": len(PHONE_RE.findall(text or "")),
    "pii_ipv4": len(IPV4_RE.findall(text or "")),
  }


def redact_pii(text: str) -> str:
  text = EMAIL_RE.sub("<EMAIL>", text)
  text = PHONE_RE.sub("<PHONE>", text)
  text = IPV4_RE.sub("<IPV4>", text)
  return text


def write_json(path: str, obj) -> None:
  os.makedirs(os.path.dirname(path), exist_ok=True)
  with open(path, "w") as f:
    json.dump(obj, f, indent=2, sort_keys=True)


def append_jsonl(path: str, obj) -> None:
  os.makedirs(os.path.dirname(path), exist_ok=True)
  with open(path, "a") as f:
    f.write(json.dumps(obj) + "\n")


def parquet_glob(input_path: str) -> tuple[str, bool]:
  """Return a (glob, recursive) for reading parquet from a path or pattern."""
  if any(ch in input_path for ch in ["*", "?"]):
    return input_path, ("**" in input_path)
  if os.path.isdir(input_path):
    return os.path.join(input_path, "**", "*.parquet"), True
  if input_path.endswith(".parquet"):
    return input_path, False
  return os.path.join(input_path, "**", "*.parquet"), True


def list_parquet_paths(input_path: str) -> List[str]:
  import glob as _glob
  pattern, recursive = parquet_glob(input_path)
  return sorted(_glob.glob(pattern, recursive=recursive))


def has_parquet(input_path: str) -> bool:
  return len(list_parquet_paths(input_path)) > 0
