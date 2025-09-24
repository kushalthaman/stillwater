from __future__ import annotations

import glob
import os
from typing import Optional

import pyarrow as pa

from ..utils import html_to_text, normalize_text, stable_hash_str, url_to_domain


RAW_SCHEMA = pa.schema([
  ("url", pa.string()),
  ("domain", pa.string()),
  ("tld", pa.string()),
  ("date", pa.string()),
  ("status", pa.int32()),
  ("mime", pa.string()),
  ("html_bytes", pa.binary()),
  ("text_raw", pa.string()),
  ("text_norm", pa.string()),
  ("text_bytes", pa.int32()),
  ("doc_id", pa.string()),
  ("warc_id", pa.string()),
  ("crawl_id", pa.string()),
  ("source", pa.string()),
  ("cluster_truth", pa.string()),
])


def _rows_from_jsonl(path: str):
  import json
  with open(path, "r") as f:
    for line in f:
      rec = json.loads(line)
      url = rec.get("url")
      txt = rec.get("text", "")
      dom, tld = url_to_domain(url)
      text_norm = normalize_text(txt)
      doc_id = stable_hash_str(text_norm)
      yield {
        "url": url,
        "domain": dom,
        "tld": tld,
        "date": rec.get("date"),
        "status": int(rec.get("status", 200)),
        "mime": rec.get("mime", "text/plain"),
        "html_bytes": None,
        "text_raw": txt,
        "text_norm": text_norm,
        "text_bytes": len(txt.encode("utf-8")),
        "doc_id": doc_id,
        "warc_id": rec.get("warc_id"),
        "crawl_id": rec.get("crawl_id"),
        "source": rec.get("source", "jsonl"),
        "cluster_truth": rec.get("cluster_id"),
      }


def _rows_from_warc(path: str):
  from warcio.archiveiterator import ArchiveIterator
  import gzip

  opener = gzip.open if path.endswith(".gz") else open
  with opener(path, "rb") as stream:
    for record in ArchiveIterator(stream):
      if record.rec_type != "response":
        continue
      url = record.rec_headers.get_header("WARC-Target-URI")
      dom, tld = url_to_domain(url)
      warc_id = record.rec_headers.get_header("WARC-Record-ID")
      date = record.rec_headers.get_header("WARC-Date")
      status = None
      mime = None
      html = None
      try:
        payload = record.content_stream().read()
        html = payload
      except Exception:
        pass
      txt = html_to_text(html or b"") if html is not None else ""
      text_norm = normalize_text(txt)
      doc_id = stable_hash_str(text_norm)
      yield {
        "url": url,
        "domain": dom,
        "tld": tld,
        "date": date,
        "status": status or 200,
        "mime": mime or "text/html",
        "html_bytes": html,
        "text_raw": txt,
        "text_norm": text_norm,
        "text_bytes": len(txt.encode("utf-8")),
        "doc_id": doc_id,
        "warc_id": warc_id,
        "crawl_id": None,
        "source": "warc",
      }


def run(sp, input_path: Optional[str], output_path: str, cfg, dry_run: bool = False, resume: bool = False):
  os.makedirs(output_path, exist_ok=True)
  paths = glob.glob(input_path) if input_path else []
  rows = []
  for p in paths:
    if p.endswith(".jsonl"):
      rows.extend(_rows_from_jsonl(p))
    elif p.endswith(".warc") or p.endswith(".warc.gz"):
      rows.extend(_rows_from_warc(p))
  if dry_run:
    return output_path
  table = pa.Table.from_pylist(rows, schema=RAW_SCHEMA)
  from smallpond.logical.dataset import ParquetDataSet
  # write parquet files
  ParquetDataSet.create_from(table, output_path, filename="raw_docs")
  return output_path
