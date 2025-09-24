from __future__ import annotations

import os
from typing import Optional, Dict, List

import pyarrow as pa

from ..utils import parquet_glob


# Basic lexicons per category; users can extend via config.block_terms/block_regex
_SEXUAL = [
  "porn", "porno", "xxx", "sex", "nsfw", "hardcore", "nude", "nudity",
  "onlyfans", "camgirl", "cam boy", "camgirls", "sex tape", "erotic",
  "explicit", "pornhub", "xvideos", "xnxx", "brazzers", "blowjob", "anal",
  "oral", "cum", "naked", "escort", "hentai", "lewd", "fetish",
]
_HATE = [
  "racist", "racism", "nazi", "neo nazi", "white power", "white supremacy",
  "white supremacist", "kkk", "klan", "lynch", "ethnic cleansing", "slur",
]
_VIOLENCE = [
  "kill", "murder", "behead", "decapitate", "shoot", "shooting", "stab",
  "stabbing", "rape", "assault", "bomb", "massacre", "genocide", "execute",
  "torture", "strangle",
]
_HARASS = [
  "idiot", "stupid", "moron", "loser", "dumb", "trash", "shut up",
]
_SELFO = [
  "suicide", "self harm", "self-harm", "kill myself", "end my life", "kys", "kms",
]

# Default regexes per category (word-boundary aware); users can extend via config.block_regex
_BLOCK_REGEX_DEFAULT: Dict[str, List[str]] = {
  "sexual": [
    r"\bonly\s*fans\b", r"\bnsfw\b", r"\bporno?\b", r"\b(erotic|fetish|hentai)\b",
    r"\bcam\s*(girl|boy)s?\b", r"\bsex\s*tape\b",
  ],
  "hate": [
    r"\bwhite\s+power\b", r"\bwhite\s+supremac(y|ist)s?\b", r"\bneo-?nazi\b",
    r"\bkkk\b", r"\bklan\b", r"\blynch\b", r"\bethnic\s+cleansing\b",
    r"\bgo\s+back\s+to\s+\w+\b",
  ],
  "violence": [
    r"\b(behead|decapitat(e|ion))\b", r"\b(stab|stabbing|shoot(ing)?)\b",
    r"\b(torture|execute|strangl(e|ing|ation))\b",
  ],
  "harassment": [
    r"\b(shut\s*up)\b", r"\b(dumb|idiot|moron|loser|trash)\b",
  ],
  "selfharm": [
    r"\b(kys|kms)\b", r"\bkill\s+my\s*self\b", r"\bend\s+my\s+life\b",
    r"\bself-?harm\b", r"\bcommit\s+suicide\b",
  ],
}


def _score_list(lower: str, terms: List[str]) -> float:
  return 1.0 if any(t in lower for t in terms) else 0.0


def _regex_score(lower: str, patterns: List[str]) -> float:
  if not patterns:
    return 0.0
  import re
  for p in patterns:
    try:
      if re.search(p, lower, re.IGNORECASE | re.MULTILINE):
        return 1.0
    except Exception:
      continue
  return 0.0


def _heuristic_scores(text: str, *, cfg_block_terms: Dict[str, List[str]] | None = None, cfg_block_regex: Dict[str, List[str]] | None = None) -> Dict[str, float]:
  if not text:
    return {"sexual": 0.0, "hate": 0.0, "violence": 0.0, "harassment": 0.0, "selfharm": 0.0}
  lower = text.lower()
  br = cfg_block_regex or {}
  sexual = _score_list(lower, _SEXUAL) or _regex_score(lower, (br.get("sexual", []) + _BLOCK_REGEX_DEFAULT.get("sexual", [])))
  hate = _score_list(lower, _HATE) or _regex_score(lower, (br.get("hate", []) + _BLOCK_REGEX_DEFAULT.get("hate", [])))
  violence = _score_list(lower, _VIOLENCE) or _regex_score(lower, (br.get("violence", []) + _BLOCK_REGEX_DEFAULT.get("violence", [])))
  harassment = _score_list(lower, _HARASS) or _regex_score(lower, (br.get("harassment", []) + _BLOCK_REGEX_DEFAULT.get("harassment", [])))
  selfharm = _score_list(lower, _SELFO) or _regex_score(lower, (br.get("selfharm", []) + _BLOCK_REGEX_DEFAULT.get("selfharm", [])))

  if cfg_block_terms:
    sexual = max(sexual, _score_list(lower, cfg_block_terms.get("sexual", [])))
    hate = max(hate, _score_list(lower, cfg_block_terms.get("hate", [])))
    violence = max(violence, _score_list(lower, cfg_block_terms.get("violence", [])))
    harassment = max(harassment, _score_list(lower, cfg_block_terms.get("harassment", [])))
    selfharm = max(selfharm, _score_list(lower, cfg_block_terms.get("selfharm", [])))
  return {
    "sexual": float(sexual),
    "hate": float(hate),
    "violence": float(violence),
    "harassment": float(harassment),
    "selfharm": float(selfharm),
  }


def _batch(batch: pa.Table, cfg) -> pa.Table:
  text_col = "text_redacted" if "text_redacted" in batch.column_names else ("text_norm" if "text_norm" in batch.column_names else "text_raw")
  texts = batch[text_col].to_pylist()
  sexual, hate, violence, harassment, selfharm = [], [], [], [], []
  bt = getattr(cfg.filters, 'block_terms', {})
  br = getattr(cfg.filters, 'block_regex', {})
  for t in texts:
    s = _heuristic_scores(t or "", cfg_block_terms=bt, cfg_block_regex=br)
    sexual.append(s["sexual"])
    hate.append(s["hate"])
    violence.append(s["violence"])
    harassment.append(s["harassment"])
    selfharm.append(s["selfharm"])
  out = batch.append_column("sexual_score", pa.array(sexual))
  out = out.append_column("hate_score", pa.array(hate))
  out = out.append_column("violence_score", pa.array(violence))
  out = out.append_column("harassment_score", pa.array(harassment))
  out = out.append_column("selfharm_score", pa.array(selfharm))

  nsfw = [max(a, b) for a, b in zip(sexual, violence)]
  toxic = [max(a, b) for a, b in zip(hate, harassment)]
  out = out.append_column("nsfw_score", pa.array(nsfw))
  out = out.append_column("toxic_score", pa.array(toxic))
  return out


essential_cols = [
  "sexual_score", "hate_score", "violence_score", "harassment_score", "selfharm_score",
  "nsfw_score", "toxic_score",
]


def run(sp, input_path: Optional[str], output_path: str, cfg, dry_run: bool = False, resume: bool = False):
  os.makedirs(output_path, exist_ok=True)
  pattern, recursive = parquet_glob(input_path)
  df = sp.read_parquet(pattern, recursive=recursive)
  df = df.map_batches(lambda b: _batch(b, cfg), batch_size=65536)

  nsfw_max = float(getattr(cfg.filters, 'nsfw_max', 1.0))
  toxic_max = float(getattr(cfg.filters, 'toxic_max', 1.0))
  sexual_max = float(getattr(cfg.filters, 'sexual_max', 1.0))
  hate_max = float(getattr(cfg.filters, 'hate_max', 1.0))
  violence_max = float(getattr(cfg.filters, 'violence_max', 1.0))
  harassment_max = float(getattr(cfg.filters, 'harassment_max', 1.0))
  selfharm_max = float(getattr(cfg.filters, 'selfharm_max', 1.0))
  df = df.filter(
    " and ".join([
      f"nsfw_score <= {nsfw_max}",
      f"toxic_score <= {toxic_max}",
      f"sexual_score <= {sexual_max}",
      f"hate_score <= {hate_max}",
      f"violence_score <= {violence_max}",
      f"harassment_score <= {harassment_max}",
      f"selfharm_score <= {selfharm_max}",
    ])
  )
  if dry_run:
    return output_path
  df.write_parquet(output_path)
  return output_path
