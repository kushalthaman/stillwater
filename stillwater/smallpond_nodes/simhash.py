from __future__ import annotations

import math
from typing import Iterable, List, Tuple


def _bit_hamming(a: int, b: int) -> int:
  return (a ^ b).bit_count()


def _bands(f_bits: int, num_bands: int) -> List[Tuple[int, int]]:
  widths: List[int] = []
  q, r = divmod(f_bits, num_bands)
  for i in range(num_bands):
    widths.append(q + (1 if i < r else 0))
  ranges: List[Tuple[int, int]] = []
  start = 0
  for w in widths:
    ranges.append((start, start + w))
    start += w
  return ranges


def simhash_signature(text: str, ngram: int = 3, f_bits: int = 64) -> int:
  s = text or ""
  if not s:
    return 0
  weights = [0] * f_bits
  length = len(s)
  if length < ngram:
    tokens: Iterable[str] = [s]
  else:
    tokens = (s[i:i+ngram] for i in range(length - ngram + 1))
  for tok in tokens:
    hv = _xxh3_64(tok)
    for b in range(f_bits):
      if (hv >> b) & 1:
        weights[b] += 1
      else:
        weights[b] -= 1
  sig = 0
  for b in range(f_bits):
    if weights[b] > 0:
      sig |= (1 << b)
  return sig


def simhash64(text: str, ngram: int = 3, f_bits: int = 64) -> int:
  return simhash_signature(text, ngram=ngram, f_bits=f_bits)


def simhash128(text: str, ngram: int = 3) -> int:
  return simhash_signature(text, ngram=ngram, f_bits=128)


def band_keys(sig: int, f_bits: int, num_bands: int) -> List[str]:
  keys: List[str] = []
  ranges = _bands(f_bits, num_bands)
  for band_idx, (start, end) in enumerate(ranges):
    width = end - start
    mask = ((1 << width) - 1) << start
    part = (sig & mask) >> start
    keys.append(f"{band_idx}:{part:0{math.ceil(width/4)}x}")
  return keys


def _xxh3_64(s: str) -> int:
  try:
    from xxhash import xxh3_64_intdigest
    return xxh3_64_intdigest(s.encode("utf-8")) & 0xFFFFFFFFFFFFFFFF
  except Exception:
    h = 0x9E3779B185EBCA87 ^ (hash(s) & 0xFFFFFFFFFFFFFFFF)
    h ^= (h >> 30) * 0xBF58476D1CE4E5B9
    h ^= (h >> 27) * 0x94D049BB133111EB
    h ^= (h >> 31)
    return h & 0xFFFFFFFFFFFFFFFF


__all__ = [
  "simhash_signature",
  "simhash64",
  "simhash128",
  "band_keys",
  "_bit_hamming",
]


