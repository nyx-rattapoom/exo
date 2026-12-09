"""exo's tokenizer loader on checkpoints whose tokenizer is Python (tokenizer_files.py):
Qwen4 packs with a ``tokenizer-compat/`` folder load from it (whatever the card's
trust_remote_code), and a Python-only one (oMLX's oQ conversions) loads for a card without
trust_remote_code from files written from its data. The repo's Python is never imported."""

from pathlib import Path

from exo.shared.types.common import ModelId
from exo.worker.engines.mlx.tests.test_tokenizer_files import (
    _python_only_checkpoint,  # pyright: ignore[reportPrivateUsage]
    _reference,  # pyright: ignore[reportPrivateUsage]
)
from exo.worker.engines.mlx.tokenizer_files import write_tiktoken_tokenizer_files
from exo.worker.engines.mlx.utils_mlx import load_tokenizer_for_model_id

MODEL_ID = ModelId("test-org/Qwen4-tiny-oQ4e-mtp")
TEXT = "<|im_start|>user\nhello world<|im_end|>\n"


def test_a_python_only_tokenizer_loads_without_its_code(tmp_path: Path) -> None:
    model = _python_only_checkpoint(tmp_path / "model")
    tokenizer = load_tokenizer_for_model_id(MODEL_ID, model, trust_remote_code=False)
    assert tokenizer.encode(TEXT, add_special_tokens=False) == _reference().encode(
        TEXT, allowed_special="all"
    )
    assert tokenizer.eos_token == "<|im_end|>"
    assert tokenizer.has_thinking
    prompt = tokenizer.apply_chat_template(
        [{"role": "user", "content": "hello"}],
        tokenize=False,
        add_generation_prompt=True,
    )
    assert "<|im_start|>user\nhello<|im_end|>" in str(prompt)
    assert not (model / "IMPORTED").exists()


def test_tokenizer_compat_is_used_whatever_the_card_says(tmp_path: Path) -> None:
    model = _python_only_checkpoint(tmp_path / "model")
    write_tiktoken_tokenizer_files(model, model / "tokenizer-compat")
    for trust_remote_code in (False, True):
        tokenizer = load_tokenizer_for_model_id(
            MODEL_ID, model, trust_remote_code=trust_remote_code
        )
        assert tokenizer.encode(TEXT, add_special_tokens=False) == _reference().encode(
            TEXT, allowed_special="all"
        )
    assert not (model / "IMPORTED").exists()
