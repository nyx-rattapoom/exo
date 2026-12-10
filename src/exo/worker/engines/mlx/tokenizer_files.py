"""Where a checkpoint's tokenizer files are, for checkpoints that ship their tokenizer as
Python (``auto_map``) next to, or instead of, plain files.

- Qwen's Qwen4 release and the MTPLX packs built from it (Youssofal/Qwen4-35B-A3B-MTPLX-*)
  ship a Python tokenizer (``tokenization_qwen4.py``, ``tiktoken.model``) and a plain-files
  copy in ``tokenizer-compat/`` (``tokenizer.json``, ``tokenizer_config.json``,
  ``chat_template.jinja``). That folder is used when it is there.
- oMLX's oQ conversions (mlx-community/Qwen4-35B-A3B-oQ*e-mtp) keep only the Python one. For
  a card that doesn't trust remote code, the same files are written from the checkpoint's
  data instead (write_tiktoken_tokenizer_files): ``tokenizer.json`` from ``tiktoken.model``
  with the pre-tokenizer regex and special tokens of its ``tokenizer_config.json``, and
  Qwen4's chat template (Qwen's ``tokenizer-compat/chat_template.jinja``, which these
  checkpoints don't ship, see models/qwen4/qwen4_chat_template.jinja). No repo code runs.
"""

import json
import shutil
from pathlib import Path
from typing import Protocol, cast

from tokenizers import AddedToken, processors
from transformers.convert_slow_tokenizer import TikTokenConverter

TOKENIZER_COMPAT_DIR = "tokenizer-compat"
TIKTOKEN_FILE = "tiktoken.model"
CHAT_TEMPLATE_FILE = "chat_template.jinja"

# Chat templates for checkpoints (by config.json model_type) whose tokenizer is Python only
_CHAT_TEMPLATES: dict[str, Path] = {
    model_type: Path(__file__).parent / "models" / "qwen4" / "qwen4_chat_template.jinja"
    for model_type in ("qwen4_moe",)
}


class _Tokenizer(Protocol):
    """The parts of tokenizers.Tokenizer used here (its stubs leave them untyped)."""

    post_processor: object

    def add_special_tokens(self, tokens: list[AddedToken]) -> int: ...

    def token_to_id(self, token: str) -> int | None: ...

    def save(self, path: str) -> None: ...


def tokenizer_files_dir(model_path: Path) -> Path:
    """The dir holding the tokenizer files of the checkpoint at ``model_path``: its
    ``tokenizer-compat/`` when that has a ``tokenizer.json``, else the checkpoint's own."""
    compat = model_path / TOKENIZER_COMPAT_DIR
    if (compat / "tokenizer.json").is_file():
        return compat
    return model_path


def needs_tiktoken_conversion(tokenizer_dir: Path) -> bool:
    """Whether the tokenizer in ``tokenizer_dir`` exists only as Python over a
    ``tiktoken.model`` (no ``tokenizer.json``)."""
    return (
        not (tokenizer_dir / "tokenizer.json").is_file()
        and (tokenizer_dir / TIKTOKEN_FILE).is_file()
        and (tokenizer_dir / "tokenizer_config.json").is_file()
    )


def _chat_template(model_path: Path, config: dict[str, object]) -> str:
    own = model_path / CHAT_TEMPLATE_FILE
    if own.is_file():
        return own.read_text()
    template = config.get("chat_template")
    if isinstance(template, str):
        return template
    model_config = model_path / "config.json"
    model_type = (
        cast(dict[str, object], json.loads(model_config.read_text())).get("model_type")
        if model_config.is_file()
        else None
    )
    bundled = _CHAT_TEMPLATES.get(model_type) if isinstance(model_type, str) else None
    if bundled is None:
        raise ValueError(
            f"{model_path}: the tokenizer is Python only (tiktoken.model) and there is no "
            "chat template to use without running it; set trust_remote_code on the card"
        )
    return bundled.read_text()


def write_tiktoken_tokenizer_files(model_path: Path, out: Path) -> None:
    """Write plain tokenizer files (``tokenizer.json``, ``tokenizer_config.json``,
    ``chat_template.jinja``) for the Python-only tokenizer of the checkpoint at
    ``model_path`` into ``out``, from its data only (module docstring)."""
    config = cast(
        dict[str, object],
        json.loads((model_path / "tokenizer_config.json").read_text()),
    )
    pattern = config.get("pretokenize_regex")
    if not isinstance(pattern, str):
        raise ValueError(
            f"{model_path}: tokenizer_config.json names no pretokenize_regex for its "
            f"{TIKTOKEN_FILE}"
        )
    decoder = cast(
        dict[str, dict[str, object]], config.get("added_tokens_decoder") or {}
    )
    tokenizer = cast(
        _Tokenizer,
        cast(
            object,
            TikTokenConverter(
                vocab_file=str(model_path / TIKTOKEN_FILE), pattern=pattern
            ).converted(),
        ),
    )
    tokenizer.post_processor = processors.ByteLevel(trim_offsets=False)
    # The special tokens follow the base vocabulary, in id order, at the ids the config
    # gives them
    for token_id, token in sorted((int(i), t) for i, t in decoder.items()):
        content = cast(str, token["content"])
        tokenizer.add_special_tokens(
            [
                AddedToken(
                    content,
                    single_word=bool(token.get("single_word", False)),
                    lstrip=bool(token.get("lstrip", False)),
                    rstrip=bool(token.get("rstrip", False)),
                    normalized=bool(token.get("normalized", False)),
                    special=bool(token.get("special", True)),
                )
            ]
        )
        if tokenizer.token_to_id(content) != token_id:
            raise ValueError(
                f"{model_path}: special token {content!r} is id {token_id} in "
                f"tokenizer_config.json, not {tokenizer.token_to_id(content)} after "
                f"{TIKTOKEN_FILE}'s vocabulary"
            )
    out.mkdir(parents=True, exist_ok=True)
    tokenizer.save(str(out / "tokenizer.json"))
    plain = {k: v for k, v in config.items() if k not in ("auto_map", "chat_template")}
    plain["tokenizer_class"] = "TokenizersBackend"
    (out / "tokenizer_config.json").write_text(json.dumps(plain, ensure_ascii=False))
    (out / CHAT_TEMPLATE_FILE).write_text(_chat_template(model_path, config))
    for name in ("special_tokens_map.json", "generation_config.json"):
        if (model_path / name).is_file():
            shutil.copyfile(model_path / name, out / name)
