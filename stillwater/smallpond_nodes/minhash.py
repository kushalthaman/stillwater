from __future__ import annotations

from typing import Callable

from smallpond.dataframe import DataFrame
import pyarrow as pa


def minhash_lsh(df: DataFrame, *, num_perm: int, n_bands: int, ngram: int, batch_sig: Callable, batch_match: Callable, max_band_group: int = 2000, emit_edges: bool = False) -> DataFrame:
  # batch_sig and batch_match are already closed over parameters
  df = df.map_batches(batch_sig, batch_size=32768)
  df = df.repartition(max(64, n_bands), hash_by="band_key")
  # Heavy-hitter cap per partition
  def _cap_partition(batch: pa.Table) -> pa.Table:
    if batch.num_rows <= max_band_group:
      return batch
    # Keep a stable sample of rows (first N) to bound candidate explosion
    take = list(range(max_band_group))
    return batch.take(pa.array(take))
  df = df.map_batches(_cap_partition, batch_size=32768)
  if emit_edges:
    # Expand within-batch pairs into edge list for global CC. Group by band_key within the batch.
    def _edges(batch: pa.Table) -> pa.Table:
      if batch.num_rows == 0:
        return batch.clear()
      band_col = batch["band_key"].to_pylist() if "band_key" in batch.column_names else ["" for _ in range(batch.num_rows)]
      ids = batch["doc_id"].to_pylist() if "doc_id" in batch.column_names else list(range(batch.num_rows))
      by_band: dict[str, list[str]] = {}
      for bk, di in zip(band_col, ids):
        by_band.setdefault(str(bk), []).append(str(di))
      src: list[str] = []
      dst: list[str] = []
      bks: list[str] = []
      for bk, members in by_band.items():
        m = len(members)
        for a in range(m):
          ia = members[a]
          for b in range(a):
            ib = members[b]
            src.append(ia); dst.append(ib); bks.append(bk)
      return pa.table({"src": pa.array(src), "dst": pa.array(dst), "band_key": pa.array(bks)})
    return df.map_batches(_edges, batch_size=32768)
  df = df.map_batches(batch_match, batch_size=32768)
  return df
