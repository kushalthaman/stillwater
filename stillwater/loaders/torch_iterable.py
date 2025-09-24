from __future__ import annotations

import glob
import os
import random
from typing import Callable, Dict, Iterable, Iterator, List, Optional

import pyarrow.parquet as pq


class PackedIterableDataset:
  """
  Minimal PyTorch-style IterableDataset for streaming packed shards.

  Expects Parquet files with columns: packed_tokens (list<int>), packed_len (int).
  """

  def __init__(
    self,
    manifest_dir: str,
    *,
    shuffle: bool = True,
    shuffle_buffer: int = 10000,
    seed: int = 1337,
    filter_fn: Optional[Callable[[Dict], bool]] = None,
    repeat: bool = True,
  ) -> None:
    self.manifest_dir = manifest_dir
    self.shuffle = shuffle
    self.shuffle_buffer = int(shuffle_buffer)
    self.seed = int(seed)
    self.filter_fn = filter_fn
    self.repeat = repeat
    self._rng = random.Random(self.seed)
    self._files = self._discover()

  def _discover(self) -> List[str]:
    return sorted(glob.glob(os.path.join(self.manifest_dir, "**", "*.parquet"), recursive=True))

  def _iter_rows(self) -> Iterable[Dict]:
    files = list(self._files)
    if self.shuffle:
      self._rng.shuffle(files)
    for path in files:
      try:
        pf = pq.ParquetFile(path)
        for batch in pf.iter_batches(batch_size=4096):
          tbl = batch.to_pydict()
          n = len(next(iter(tbl.values()))) if tbl else 0
          for i in range(n):
            row = {k: v[i] for k, v in tbl.items()}
            if self.filter_fn and not self.filter_fn(row):
              continue
            yield row
      except Exception:
        continue

  def __iter.torch__(self) -> Iterator[Dict]:
    return self.__iter__()

  def __iter__(self) -> Iterator[Dict]:
    rng = random.Random(self.seed)
    buf: List[Dict] = []
    def flush() -> Iterator[Dict]:
      if self.shuffle:
        rng.shuffle(buf)
      while buf:
        yield buf.pop()
    while True:
      for row in self._iter_rows():
        buf.append(row)
        if len(buf) >= self.shuffle_buffer:
          for out in flush():
            yield out
      for out in flush():
        yield out
      if not self.repeat:
        break

from __future__ import annotations

import glob
import json
import os
import random
from typing import Iterator, List, Optional

import pyarrow.parquet as pq

try:
  import torch
  from torch.utils.data import IterableDataset
except Exception:
  IterableDataset = object


class PackedIterableDataset(IterableDataset):
  def __init__(self, shards_dir: str, seed: int = 0, shuffle: bool = True):
    super().__init__()
    self.shards_dir = shards_dir
    self.seed = seed
    self.shuffle = shuffle
    self.paths = sorted(glob.glob(os.path.join(shards_dir, "**", "*.parquet"), recursive=True))

  def __iter__(self) -> Iterator[List[int]]:
    rng = random.Random(self.seed)
    paths = list(self.paths)
    if self.shuffle:
      rng.shuffle(paths)
    for p in paths:
      table = pq.read_table(p, columns=["packed_tokens"])
      for arr in table.column(0).to_pylist():
        yield list(arr)

  def set_epoch(self, epoch: int):
    self.seed = self.seed + epoch
