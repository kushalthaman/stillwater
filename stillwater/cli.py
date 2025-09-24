import argparse
import os
from typing import Optional

from .config import load_config
from . import session as stws
from .pipeline import (
  extract as p_extract,
  normalize as p_normalize,
  lid as p_lid,
  pii as p_pii,
  harmful as p_harmful,
  quality_rules as p_quality_rules,
  quality_clf as p_quality_clf,
  dedup_exact as p_dedup_exact,
  dedup_minhash as p_dedup_minhash,
  dedup_simhash as p_dedup_simhash,
  dedup_edges as p_dedup_edges,
  clusters as p_clusters,
  dedup_bloom as p_dedup_bloom,
  tokenize as p_tokenize,
  pack as p_pack,
  mixture as p_mixture,
  export as p_export,
)


def _common_parser(sub):
  sub.add_argument("--input", required=False)
  sub.add_argument("--output", required=False)
  sub.add_argument("--config", required=False)
  sub.add_argument("--data-root", dest="data_root", required=False)
  sub.add_argument("--num-executors", dest="num_executors", type=int, required=False)
  sub.add_argument("--resume", action="store_true")
  sub.add_argument("--dry-run", action="store_true")
  sub.add_argument("--platform", required=False)
  sub.add_argument("--metrics-path", required=False)


def _init_session(args):
  return stws.init(num_executors=args.num_executors, data_root=args.data_root, platform=args.platform)


def _run_stage(func, args):
  cfg = load_config(args.config)
  sp = _init_session(args)
  return func.run(sp, args.input, args.output, cfg, dry_run=args.dry_run, resume=args.resume)


def main(argv: Optional[list] = None):
  parser = argparse.ArgumentParser(prog="stillwater")
  subparsers = parser.add_subparsers(dest="cmd", required=True)

  for name in [
    "ingest", "extract", "normalize", "lid", "pii", "harmful", "quality_rules",
    "quality_clf", "dedup_exact", "dedup_fuzzy", "dedup_simhash", "dedup_bloom", "dedup_edges", "clusters",
    "tokenize", "pack", "mixture", "export", "all"
  ]:
    p = subparsers.add_parser(name)
    _common_parser(p)

  # ops subcommands: compact|vacuum|snapshot
  ops = subparsers.add_parser("ops")
  ops_sub = ops.add_subparsers(dest="ops_cmd", required=True)
  p_compact = ops_sub.add_parser("compact")
  p_compact.add_argument("--input", required=True)
  p_compact.add_argument("--target-mb", dest="target_mb", type=int, default=512)
  p_compact.add_argument("--output", required=False)
  p_vac = ops_sub.add_parser("vacuum")
  p_vac.add_argument("--input", required=True)
  p_snap = ops_sub.add_parser("snapshot")
  p_snap.add_argument("--input", required=True)
  p_snap.add_argument("--target-root", dest="target_root", required=False)

  args = parser.parse_args(argv)

  if args.cmd == "extract":
    _run_stage(p_extract, args)
  elif args.cmd == "normalize":
    _run_stage(p_normalize, args)
  elif args.cmd == "lid":
    _run_stage(p_lid, args)
  elif args.cmd == "pii":
    _run_stage(p_pii, args)
  elif args.cmd == "harmful":
    _run_stage(p_harmful, args)
  elif args.cmd == "quality_rules":
    _run_stage(p_quality_rules, args)
  elif args.cmd == "quality_clf":
    _run_stage(p_quality_clf, args)
  elif args.cmd == "dedup_exact":
    _run_stage(p_dedup_exact, args)
  elif args.cmd in ("dedup_fuzzy",):
    _run_stage(p_dedup_minhash, args)
  elif args.cmd == "dedup_simhash":
    _run_stage(p_dedup_simhash, args)
  elif args.cmd == "dedup_bloom":
    _run_stage(p_dedup_bloom, args)
  elif args.cmd == "dedup_edges":
    _run_stage(p_dedup_edges, args)
  elif args.cmd == "clusters":
    _run_stage(p_clusters, args)
  elif args.cmd == "tokenize":
    _run_stage(p_tokenize, args)
  elif args.cmd == "pack":
    _run_stage(p_pack, args)
  elif args.cmd == "mixture":
    _run_stage(p_mixture, args)
  elif args.cmd == "export":
    _run_stage(p_export, args)
  elif args.cmd == "all":
    # Simplified linear pipeline wiring
    tmp1 = args.output or os.path.join(args.input or "", "_stw")
    paths = {
      "extract": os.path.join(tmp1, "01_extract"),
      "normalize": os.path.join(tmp1, "02_normalize"),
      "lid": os.path.join(tmp1, "03_lid"),
      "pii": os.path.join(tmp1, "04_pii"),
      "harmful": os.path.join(tmp1, "05_harmful"),
      "qrules": os.path.join(tmp1, "06_quality_rules"),
      "qclf": os.path.join(tmp1, "07_quality_clf"),
      "dedup": os.path.join(tmp1, "08_dedup"),
      "tok": os.path.join(tmp1, "09_tok"),
      "pack": os.path.join(tmp1, "10_pack"),
      "mix": os.path.join(tmp1, "11_mix"),
      "export": args.output or os.path.join(tmp1, "12_export"),
    }
    cfg = load_config(args.config)
    sp = _init_session(args)
    src = args.input
    src = p_extract.run(sp, src, paths["extract"], cfg)
    src = p_normalize.run(sp, src, paths["normalize"], cfg)
    src = p_lid.run(sp, src, paths["lid"], cfg)
    src = p_pii.run(sp, src, paths["pii"], cfg)
    src = p_harmful.run(sp, src, paths["harmful"], cfg)
    src = p_quality_rules.run(sp, src, paths["qrules"], cfg)
    src = p_quality_clf.run(sp, src, paths["qclf"], cfg)
    src = p_dedup_exact.run(sp, src, paths["dedup"], cfg)
    src = p_dedup_minhash.run(sp, src, paths["dedup"], cfg)
    src = p_tokenize.run(sp, src, paths["tok"], cfg)
    src = p_pack.run(sp, src, paths["pack"], cfg)
    _ = p_mixture.run(sp, src, paths["mix"], cfg)
    _ = p_export.run(sp, src, paths["export"], cfg)
  else:
    # ops commands
    if args.cmd == "ops":
      from .ops import compact_parquet, vacuum_dir, snapshot_dir
      if args.ops_cmd == "compact":
        out = compact_parquet(args.input, args.output, target_mb=args.target_mb)
        print(f"Compacted: {args.input} -> {out}")
      elif args.ops_cmd == "vacuum":
        vacuum_dir(args.input)
        print(f"Vacuumed: {args.input}")
      elif args.ops_cmd == "snapshot":
        snap = snapshot_dir(args.input, args.target_root)
        print(f"Snapshot: {snap}")
      return
    parser.error(f"Unknown command: {args.cmd}")


if __name__ == "__main__":
  main()
