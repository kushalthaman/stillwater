from __future__ import annotations

import os
from typing import Optional, Dict

import pyarrow as pa
import pyarrow.parquet as pq
import time

from ..utils import parquet_glob, write_json
from ..metrics import Metrics, StageTimer


class UF:
  def __init__(self):
    self.p: Dict[str, str] = {}
    self.r: Dict[str, int] = {}
  def find(self, x: str) -> str:
    if x not in self.p:
      self.p[x] = x; self.r[x] = 0
      return x
    while self.p[x] != x:
      self.p[x] = self.p[self.p[x]]
      x = self.p[x]
    return x
  def union(self, a: str, b: str):
    ra, rb = self.find(a), self.find(b)
    if ra == rb:
      return
    if self.r[ra] == self.r[rb]:
      self.p[rb] = ra; self.r[ra] += 1
    elif self.r[ra] > self.r[rb]:
      self.p[rb] = ra
    else:
      self.p[ra] = rb


def run(sp, input_path: Optional[str], output_path: str, cfg, dry_run: bool = False, resume: bool = False):
  if not input_path:
    return output_path
  os.makedirs(output_path, exist_ok=True)

  metrics = Metrics(stage="clusters", output_dir=output_path)
  t0 = time.time()

  pattern, recursive = parquet_glob(input_path)
  edges = sp.read_parquet(pattern, recursive=recursive)

  edges = edges.map("cast(src as varchar) as src, cast(dst as varchar) as dst")

  def _load_prev():
    try:
      p_prev, rec_prev = parquet_glob(output_path)
      prev = sp.read_parquet(p_prev, recursive=rec_prev)
      return prev.map("cast(doc_id as varchar) as doc_id, cast(cluster_id as varchar) as label")
    except Exception:
      return None

  vertices = sp.partial_sql(
    "select src as id from {0} union all select dst as id from {0}", edges
  )
  vertices = sp.partial_sql("select distinct id from {0}", vertices)

  labels = sp.partial_sql("select id as doc_id, id as label from {0}", vertices)
  if resume:
    prev = _load_prev()
    if prev is not None:
      labels = sp.partial_sql(
        "select v.id as doc_id, coalesce(p.label, v.id) as label from {0} v left join {1} p on p.doc_id = v.id",
        vertices, prev,
      )

  adj1 = sp.partial_sql("select src as a, dst as b from {0}", edges)
  adj2 = sp.partial_sql("select dst as a, src as b from {0}", edges)
  adj = sp.partial_sql("select * from {0} union all select * from {1}", adj1, adj2)

  max_iter = int(getattr(getattr(cfg, 'dedup', object()), 'max_cc_iter', 10))
  iters = 0
  with StageTimer(metrics, "cc_time_s"):
    while iters < max_iter:
      self_cand = labels.map("doc_id as id, label as cand")
      neigh = sp.partial_sql(
        "select a as id, l.label as cand from {0} adj join {1} l on l.doc_id = adj.b",
        adj, labels,
      )
      all_cand = sp.partial_sql("select * from {0} union all select * from {1}", self_cand, neigh)
      new_labels = sp.partial_sql(
        "select id as doc_id, min(cand) as label from {0} group by id",
        all_cand,
      )
      joined = sp.partial_sql(
        "select count(*) as changes from {0} nl join {1} ol on nl.doc_id = ol.doc_id where nl.label <> ol.label",
        new_labels, labels,
      )
      ch_tbl = joined.to_arrow()
      changes = int(ch_tbl["changes"][0].as_py()) if ch_tbl.num_rows else 0
      labels = new_labels
      iters += 1
      if changes == 0:
        break

  clusters = labels
  stats = sp.partial_sql("select label as cluster_id, count(*) as size from {0} group by label", clusters)

  if dry_run:
    return output_path

  out_tbl = sp.partial_sql("select doc_id, label as cluster_id from {0}", clusters).to_arrow()
  pq.write_table(out_tbl, os.path.join(output_path, "clusters.parquet"))
  stats_tbl = stats.to_arrow()
  pq.write_table(stats_tbl, os.path.join(output_path, "cluster_stats.parquet"))

  metrics.set("iterations", float(iters))
  try:
    metrics.set("num_vertices", float(out_tbl.num_rows))
  except Exception:
    pass
  metrics.write()

  meta = {
    "iterations": iters,
    "seconds": time.time() - t0,
  }
  write_json(os.path.join(output_path, "run_meta.json"), meta)
  return output_path


