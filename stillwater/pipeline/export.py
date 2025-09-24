from __future__ import annotations

import glob
import os
from typing import Optional

import pyarrow as pa

from ..utils import write_json


def run(sp, input_path: Optional[str], output_path: str, cfg, dry_run: bool = False, resume: bool = False):
  os.makedirs(output_path, exist_ok=True)
  # summarize packed shards
  paths = sorted(glob.glob(os.path.join(input_path or "", "**", "*.parquet"), recursive=True))
  manifest = {
    "format": getattr(cfg.output, 'format', 'parquet'),
    "input": input_path,
    "shards": paths,
  }
  if not dry_run:
    write_json(os.path.join(output_path, "manifest.json"), manifest)
  return output_path
