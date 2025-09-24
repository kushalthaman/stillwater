from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Any

import yaml


@dataclass
class RunConfig:
  name: str = "run"
  data_root: Optional[str] = None


@dataclass
class FiltersConfig:
  languages: List[str] = field(default_factory=lambda: ["en"]) 
  lid_min_score: float = 0.7
  nsfw_max: float = 1.0
  toxic_max: float = 1.0
  sexual_max: float = 1.0
  hate_max: float = 1.0
  violence_max: float = 1.0
  harassment_max: float = 1.0
  selfharm_max: float = 1.0
  use_ml: bool = False
  ml_model: Optional[str] = None
  ml_weight: float = 0.5
  block_terms: Dict[str, List[str]] = field(default_factory=dict)
  block_regex: Dict[str, List[str]] = field(default_factory=dict)
  gopher: Dict[str, Any] = field(default_factory=dict)


@dataclass
class DedupMinHashConfig:
  n_hashes: int = 64
  n_bands: int = 16
  ngram: int = 5
  jaccard_min: float = 0.8
  min_token_len: int = 1
  use_vectorized: bool = True
  token_hash: str = "sha1"
  prune_type: str = "edit"
  prune_threshold: float = 0.85
  emit_all: bool = False
  emit_edges: bool = False
  max_band_group: int = 2000
  band_skip_policy: str = "split"
  granularity: str = "doc"
  incremental: bool = False


@dataclass
class DedupEmbedRecheckConfig:
  enabled: bool = False
  sim_min: float = 0.92


@dataclass
class DedupConfig:
  exact_line: bool = True
  minhash: DedupMinHashConfig = field(default_factory=DedupMinHashConfig)
  embed_recheck: DedupEmbedRecheckConfig = field(default_factory=DedupEmbedRecheckConfig)


@dataclass
class BloomConfig:
  key_column: str = "text_raw"  # one of: text_redacted, text_norm, text_raw, or custom
  error_rate: float = 1e-5
  hash_algo: str = "sha1"  # sha1 or xxh3
  capacity: Optional[int] = None  # if None, estimated from input rows
  write_removed: bool = False  # if True, write removed rows to output/_removed


@dataclass
class TokenizeConfig:
  tokenizer: str = "gpt2"
  add_eos: bool = True
  backend: str = "hf_tokenizers"
  sp_model: Optional[str] = None
  batch_size: int = 1024


@dataclass
class PackConfig:
  strategy: str = "dynamic"
  max_seq_len: int = 2048


@dataclass
class OutputConfig:
  format: str = "mds"
  shard_target_tokens: int = 50_000_000


@dataclass
class MixtureConfig:
  weights: Dict[str, float] = field(default_factory=dict)


@dataclass
class PlatformConfig:
  num_executors: int = 1
  bind_numa_node: bool = False
  shuffle_spill_dir: Optional[str] = None
  external_shuffle_root: Optional[str] = None
  backend: str = "ray" # or spark
  use_gpu: bool = False


@dataclass
class TablesConfig:
  format: str = "parquet"
  catalog_uri: Optional[str] = None
  warehouse: Optional[str] = None
  raw_docs: str = "tables/raw_docs"
  scored_docs: str = "tables/scored_docs"
  dedup_edges: str = "tables/dedup_edges"
  clusters: str = "tables/clusters"
  packed_shards: str = "tables/packed_shards"
  partition_raw: List[str] = field(default_factory=lambda: ["date"]) 
  partition_edges: List[str] = field(default_factory=lambda: ["band_prefix"]) 
  partition_clusters: List[str] = field(default_factory=lambda: [])
  snapshot_ttl_days: int = 30
  compaction_target_MB: int = 512


@dataclass
class SecurityConfig:
  redact_policy: str = "mask"
  regions: List[str] = field(default_factory=lambda: ["US"])
  detect_email: bool = True
  detect_phone: bool = True
  detect_ipv4: bool = True
  detect_ipv6: bool = True
  detect_credit_card: bool = True
  detect_ssn: bool = True
  detect_iban: bool = True
  detect_crypto: bool = True
  detect_api_keys: bool = True


@dataclass
class StillwaterConfig:
  run: RunConfig = field(default_factory=RunConfig)
  filters: FiltersConfig = field(default_factory=FiltersConfig)
  dedup: DedupConfig = field(default_factory=DedupConfig)
  bloom: BloomConfig = field(default_factory=BloomConfig)
  tokenize: TokenizeConfig = field(default_factory=TokenizeConfig)
  pack: PackConfig = field(default_factory=PackConfig)
  output: OutputConfig = field(default_factory=OutputConfig)
  mixture: MixtureConfig = field(default_factory=MixtureConfig)
  platform: PlatformConfig = field(default_factory=PlatformConfig)
  tables: TablesConfig = field(default_factory=TablesConfig)
  security: SecurityConfig = field(default_factory=SecurityConfig)
  extra: Dict[str, Any] = field(default_factory=dict)


def load_config(path: Optional[str]) -> StillwaterConfig:
  if not path:
    return StillwaterConfig()
  with open(path, "r") as f:
    data = yaml.safe_load(f) or {}
  def merge(dc, d):
    for k, v in d.items():
      if not hasattr(dc, k):
        if hasattr(dc, "extra") and isinstance(dc.extra, dict):
          dc.extra[k] = v
        continue
      cur = getattr(dc, k)
      if hasattr(cur, "__dataclass_fields__") and isinstance(v, dict):
        merge(cur, v)
      else:
        setattr(dc, k, v)
  cfg = StillwaterConfig()
  merge(cfg, data)
  return cfg
