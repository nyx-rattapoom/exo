# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportAny=false
"""Plain tokenizer files for checkpoints whose tokenizer is Python (tokenizer_files.py):
- a ``tokenizer-compat/`` folder (Qwen's Qwen4 release, MTPLX packs) is preferred;
- a Python-only tokenizer over a ``tiktoken.model`` (oMLX's oQ conversions) is written as a
  ``tokenizer.json`` that encodes and decodes like tiktoken itself (what the repo's
  ``tokenization_qwen4.py`` runs), with the special tokens at their ids, and loads without
  remote code: the repo's Python is never imported;
- the chat template is the checkpoint's own, else Qwen4's (shipped unchanged), else refused.
"""

import base64
import hashlib
import json
from pathlib import Path
from typing import cast

import pytest
import tiktoken
from tokenizers import Tokenizer
from transformers import AutoTokenizer, PreTrainedTokenizerBase

from exo.worker.engines.mlx import tokenizer_files
from exo.worker.engines.mlx.tokenizer_files import (
    needs_tiktoken_conversion,
    tokenizer_files_dir,
    write_tiktoken_tokenizer_files,
)

# Qwen4's pre-tokenizer regex (tokenizer_config.json's pretokenize_regex)
PATTERN = (
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}"
    r"| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
)
MERGES = [b"he", b"ll", b"hell", b"hello", b" w", b"or", b" wor", b"ld", b" world"]
SPECIALS = ["<|endoftext|>", "<|im_start|>", "<|im_end|>", "<think>", "</think>"]
# git's blob id of Qwen/Qwen4-35B-A3B's tokenizer-compat/chat_template.jinja (= the
# MTPLX packs' and mlx-community/Qwen4-35B-A3B-4bit's chat_template.jinja)
QWEN4_TEMPLATE_BLOB = "b197b4ac286fe3d94b5958305738eb4467f7fd0c"
TEXTS = [
    "hello world",
    "Hello, World! It's 2026: 12 apples cost $3.50\n\n  indented\ttab",
    "<|im_start|>user\nhello<|im_end|>\n<|im_start|>assistant\n<think>\n</think>\n",
    "naïve café — 日本語のテキスト, emoji 🙂 and Ü",
]


def _ranks() -> dict[bytes, int]:
    ranks = {bytes([b]): b for b in range(256)}
    for token in MERGES:
        ranks[token] = len(ranks)
    return ranks


def _python_only_checkpoint(path: Path, model_type: str = "qwen4_moe") -> Path:
    """A checkpoint laid out like mlx-community/Qwen4-35B-A3B-oQ4e-mtp's tokenizer files: a
    tiktoken.model, a tokenizer_config.json naming its Python class, and that Python (which
    leaves a marker if it is ever imported)."""
    path.mkdir(parents=True)
    ranks = _ranks()
    (path / "tiktoken.model").write_text(
        "".join(
            f"{base64.b64encode(token).decode()} {rank}\n"
            for token, rank in ranks.items()
        )
    )
    first = len(ranks)
    (path / "tokenizer_config.json").write_text(
        json.dumps(
            {
                "added_tokens_decoder": {
                    str(first + i): {
                        "content": content,
                        "lstrip": False,
                        "normalized": False,
                        "rstrip": False,
                        "single_word": False,
                        "special": True,
                    }
                    for i, content in enumerate(SPECIALS)
                },
                "eos_token": "<|im_end|>",
                "pad_token": "<|endoftext|>",
                "bos_token": None,
                "add_bos_token": False,
                "model_max_length": 1048576,
                "tokenizer_class": "Qwen4Tokenizer",
                "pretokenize_regex": PATTERN,
                "auto_map": {
                    "AutoTokenizer": ["tokenization_qwen4.Qwen4Tokenizer", None]
                },
            }
        )
    )
    (path / "tokenization_qwen4.py").write_text(
        "from pathlib import Path\n"
        f"Path({str(path / 'IMPORTED')!r}).write_text('repo code ran')\n"
    )
    (path / "config.json").write_text(json.dumps({"model_type": model_type}))
    return path


def _reference() -> tiktoken.Encoding:
    """The tokenizer as the repo's tokenization_qwen4.py builds it."""
    ranks = _ranks()
    return tiktoken.Encoding(
        name="reference",
        pat_str=PATTERN,
        mergeable_ranks=ranks,
        special_tokens={s: len(ranks) + i for i, s in enumerate(SPECIALS)},
    )


def test_the_written_tokenizer_encodes_like_tiktoken(tmp_path: Path) -> None:
    model = _python_only_checkpoint(tmp_path / "model")
    assert needs_tiktoken_conversion(model)
    out = tmp_path / "out"
    write_tiktoken_tokenizer_files(model, out)
    written = Tokenizer.from_file(str(out / "tokenizer.json"))
    reference = _reference()
    for text in TEXTS:
        ids = written.encode(text, add_special_tokens=False).ids
        assert ids == reference.encode(text, allowed_special="all"), text
        assert written.decode(ids, skip_special_tokens=False) == text
    for i, special in enumerate(SPECIALS):
        assert written.token_to_id(special) == len(_ranks()) + i
    assert not (model / "IMPORTED").exists()


def test_the_written_files_load_without_remote_code(tmp_path: Path) -> None:
    model = _python_only_checkpoint(tmp_path / "model")
    out = tmp_path / "out"
    write_tiktoken_tokenizer_files(model, out)
    config = json.loads((out / "tokenizer_config.json").read_text())
    assert "auto_map" not in config and config["tokenizer_class"] == "TokenizersBackend"
    tokenizer = cast(
        PreTrainedTokenizerBase,
        AutoTokenizer.from_pretrained(out, trust_remote_code=False),
    )
    assert tokenizer.eos_token == "<|im_end|>"
    assert tokenizer.encode("hello world", add_special_tokens=False) == (
        _reference().encode("hello world")
    )
    rendered = tokenizer.apply_chat_template(
        [{"role": "user", "content": "hello"}],
        tokenize=False,
        add_generation_prompt=True,
    )
    assert isinstance(rendered, str)
    assert "<|im_start|>user\nhello<|im_end|>" in rendered
    assert rendered.rstrip().endswith("<|im_start|>assistant\n<think>".rstrip())
    assert not (model / "IMPORTED").exists()


def test_the_chat_template_is_the_checkpoints_own_else_qwen4s_else_refused(
    tmp_path: Path,
) -> None:
    bundled = tokenizer_files._CHAT_TEMPLATES["qwen4_moe"]  # pyright: ignore[reportPrivateUsage]
    data = bundled.read_bytes()
    assert (
        hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest() == QWEN4_TEMPLATE_BLOB
    )
    model = _python_only_checkpoint(tmp_path / "qwen4")
    write_tiktoken_tokenizer_files(model, tmp_path / "out")
    assert (tmp_path / "out" / "chat_template.jinja").read_text() == bundled.read_text()

    (model / "chat_template.jinja").write_text("{{ messages[0]['content'] }}")
    write_tiktoken_tokenizer_files(model, tmp_path / "own")
    assert (tmp_path / "own" / "chat_template.jinja").read_text() == (
        "{{ messages[0]['content'] }}"
    )

    other = _python_only_checkpoint(tmp_path / "other", model_type="other")
    with pytest.raises(ValueError, match="no chat template"):
        write_tiktoken_tokenizer_files(other, tmp_path / "refused")


def test_tokenizer_compat_is_preferred(tmp_path: Path) -> None:
    model = _python_only_checkpoint(tmp_path / "model")
    assert tokenizer_files_dir(model) == model
    compat = model / "tokenizer-compat"
    compat.mkdir()
    (compat / "tokenizer_config.json").write_text("{}")
    # Only a folder with a tokenizer.json counts
    assert tokenizer_files_dir(model) == model
    (compat / "tokenizer.json").write_text("{}")
    assert tokenizer_files_dir(model) == compat
    assert not needs_tiktoken_conversion(compat)
