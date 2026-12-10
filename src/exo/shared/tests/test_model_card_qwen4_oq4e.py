"""The built-in card of oMLX's Qwen4-35B-A3B oQ4e-mtp conversion: no remote code, its own
n-gram table, the Qwen4 card's sampling defaults and vision, and a resident size that
leaves out the n-gram table and the MTP head."""

import tomllib
from pathlib import Path

from exo.shared.constants import RESOURCES_DIR
from exo.shared.models.model_cards import ModelCard

_CARDS = Path(RESOURCES_DIR) / "inference_model_cards/qwen4"
# The checkpoint's n-gram table: 12,800,286,7xx bytes, outside memory_size
_TABLE_BYTES = 12_800_286_720


def _load(name: str) -> ModelCard:
    return ModelCard.model_validate(
        tomllib.loads((_CARDS / f"{name}.toml").read_text())
    )


def test_the_qwen4_oq4e_card() -> None:
    card = _load("mlx-community--Qwen4-35B-A3B-oQ4e-mtp")
    qwen4 = _load("mlx-community--Qwen4-35B-A3B-4bit")
    assert card.model_id == "mlx-community/Qwen4-35B-A3B-oQ4e-mtp"
    assert not card.trust_remote_code
    assert card.ngram_table_repo() is None
    assert card.model_type == "qwen4_moe"
    assert card.sampling_defaults == qwen4.sampling_defaults
    assert card.capabilities == qwen4.capabilities
    assert card.reasoning_dialect == qwen4.reasoning_dialect
    assert card.context_length == qwen4.context_length
    assert card.vision is not None and qwen4.vision is not None
    assert card.vision.image_token_id == qwen4.vision.image_token_id
    assert card.vision.weights_repo == card.model_id
    assert card.memory_size is not None
    assert card.memory_size.in_bytes + _TABLE_BYTES < card.storage_size.in_bytes
