from __future__ import annotations

import os
from typing import Optional

import pyarrow as pa

from ..metrics import Metrics, StageTimer
from ..utils import parquet_glob


class _Tok:
	_cache = {}

	@classmethod
	def get(cls, name: str, backend: str, sp_model: Optional[str]):
		key = (backend, name, sp_model)
		if key in cls._cache:
			return cls._cache[key]
		if backend == "hf_tokenizers":
			from tokenizers import Tokenizer
			tok = Tokenizer.from_pretrained(name)
		elif backend == "hf_transformers":
			from transformers import AutoTokenizer
			tok = AutoTokenizer.from_pretrained(name, use_fast=True)
		elif backend == "sentencepiece":
			import sentencepiece as spm
			sp = spm.SentencePieceProcessor()
			model_path = sp_model or name
			sp.load(model_path)
			tok = sp
		else:
			raise ValueError(f"unknown tokenizer backend: {backend}")
		cls._cache[key] = tok
		return tok


def _pick_texts(batch: pa.Table) -> list[str]:
	preferred = ("text_redacted", "text_norm", "text_raw", "text")
	for name in preferred:
		if name in batch.column_names:
			try:
				vals = batch[name].to_pylist()
				return [v if isinstance(v, str) else (v.as_py() if hasattr(v, "as_py") and isinstance(v.as_py(), str) else "") for v in vals]
			except Exception:
				pass
	# fallback: pick first string-typed column by index
	for i, field in enumerate(batch.schema):
		try:
			if pa.types.is_string(field.type):
				vals = batch.column(i).to_pylist()
				return [v if isinstance(v, str) else (v.as_py() if hasattr(v, "as_py") and isinstance(v.as_py(), str) else "") for v in vals]
		except Exception:
			continue
	# final fallback: empty strings
	return ["" for _ in range(batch.num_rows)]


def _encode(tok, backend: str, texts: list[str], add_eos: bool) -> tuple[list[list[int]], list[int]]:
	ids: list[list[int]] = []
	num_tokens: list[int] = []
	if backend == "hf_tokenizers":
		encs = tok.encode_batch([t or "" for t in texts])
		for e in encs:
			row = list(e.ids)
			if add_eos and hasattr(tok, "token_to_id"):
				eos_id = tok.token_to_id("") or tok.token_to_id("<|endoftext|>") or 50256
				row = row + [eos_id]
			ids.append(row)
			num_tokens.append(len(row))
	elif backend == "hf_transformers":
		enc = tok(texts, add_special_tokens=False, padding=False, truncation=False)
		for row in enc["input_ids"]:
			arr = list(row)
			if add_eos:
				eos_id = getattr(tok, "eos_token_id", None) or 50256
				arr = arr + [int(eos_id)]
			ids.append(arr)
			num_tokens.append(len(arr))
	elif backend == "sentencepiece":
		for t in texts:
			row = tok.encode_as_ids(t or "")
			if add_eos:
				try:
					eos_id = tok.piece_to_id("</s>")
				except Exception:
					eos_id = 1
				row = list(row) + [int(eos_id)]
			ids.append(list(row))
			num_tokens.append(len(row))
	else:
		raise ValueError(backend)
	return ids, num_tokens


def _batch(batch: pa.Table, name: str, add_eos: bool, backend: str, sp_model: Optional[str]) -> pa.Table:
	tok = _Tok.get(name, backend, sp_model)
	texts = _pick_texts(batch)
	ids, num_tokens = _encode(tok, backend, texts, add_eos)
	return pa.table({"tokens": pa.array(ids), "num_tokens": pa.array(num_tokens)})


def run(sp, input_path: Optional[str], output_path: str, cfg, dry_run: bool = False, resume: bool = False):
	os.makedirs(output_path, exist_ok=True)
	name = getattr(cfg.tokenize, 'tokenizer', 'gpt2')
	add_eos = bool(getattr(cfg.tokenize, 'add_eos', True))
	backend = getattr(cfg.tokenize, 'backend', 'hf_tokenizers')
	sp_model = getattr(cfg.tokenize, 'sp_model', None)
	bs = int(getattr(cfg.tokenize, 'batch_size', 1024))
	pattern, recursive = parquet_glob(input_path)
	metrics = Metrics(stage="tokenize", output_dir=output_path)
	df = sp.read_parquet(pattern, recursive=recursive)
	with StageTimer(metrics, "tokenize_time_s"):
		df = df.map_batches(lambda b: _batch(b, name, add_eos, backend, sp_model), batch_size=bs)
		if dry_run:
			return output_path
		df.write_parquet(output_path)

	try:
		from smallpond.logical.dataset import ParquetDataSet
		rows = ParquetDataSet([os.path.join(output_path, "**", "*.parquet")], recursive=True).num_rows
		metrics.set("tokenized_rows", float(rows))
	except Exception:
		pass
	metrics.write()
	return output_path
