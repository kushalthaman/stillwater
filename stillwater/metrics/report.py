from __future__ import annotations

import json
import os
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Dict, Any, Optional


@dataclass
class Metrics:
  stage: str
  output_dir: str
  counters: Dict[str, float] = field(default_factory=dict)
  timers: Dict[str, float] = field(default_factory=dict)

  def incr(self, key: str, value: float = 1.0):
    self.counters[key] = self.counters.get(key, 0.0) + value

  def set(self, key: str, value: float):
    self.counters[key] = value

  def add_time(self, key: str, secs: float):
    self.timers[key] = self.timers.get(key, 0.0) + secs

  def write(self):
    os.makedirs(self.output_dir, exist_ok=True)
    path = os.path.join(self.output_dir, f"metrics_{self.stage}.json")
    with open(path, "w") as f:
      json.dump({"stage": self.stage, "counters": self.counters, "timers": self.timers}, f, indent=2)
    return path


@contextmanager
def StageTimer(metrics: Metrics, name: str):
  t0 = time.time()
  try:
    yield
  finally:
    metrics.add_time(name, time.time() - t0)
