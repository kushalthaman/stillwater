from __future__ import annotations

import os
from typing import Optional

import pyarrow as pa

from ..utils import write_json


def run(sp, input_path: Optional[str], output_path: str, cfg, dry_run: bool = False, resume: bool = False):
  os.makedirs(output_path, exist_ok=True)
  weights = getattr(cfg.mixture, 'weights', {}) or {}
  # simple manifest referencing input path and global weights
  manifest = {
    "inputs": [input_path],
    "weights": weights,
  }
  if not dry_run:
    write_json(os.path.join(output_path, "mixture.json"), manifest)
  return output_path
