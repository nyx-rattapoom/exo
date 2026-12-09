"""The built-in cards of the third-party Qwen4-35B-A3B packs (oMLX's oQ4e-mtp, MTPLX):
no remote code, their own n-gram table, the Qwen4 card's sampling defaults and vision,
and a resident size that leaves out the n-gram table and the MTP head."""

import tomllib
from pathlib import Path

import pytest

from exo.shared.constants import RESOURCES_DIR
from exo.shared.models.model_cards import ModelCard

_CARDS = Path(RESOURCES_DIR) / "inference_model_cards/qwen3"
_PACKS = [
    "mlx-community--Qwen4-35B-A3B-oQ4e-mtp",
    "Youssofal--Qwen4-35B-A3B-MTPLX-Bare-Speed",
    "Youssofal--Qwen4-35B-A3B-MTPLX-Optimized-Speed",
    "Youssofal--Qwen4-35B-A3B-MTPLX-Optimized-Quality",
]
# Each pack's n-gram table: 12,800,286,7xx bytes, outside memory_size
_TABLE_BYTES = 12_800_286_720


def _load(name: str) -> ModelCard:
    return ModelCard.model_validate(
        tomllib.loads((_CARDS / f"{name}.toml").read_text())
    )


@pytest.mark.parametrize("name", _PACKS)
def test_a_qwen4_pack_card(name: str) -> None:
    card = _load(name)
    qwen4 = _load("mlx-community--Qwen4-35B-A3B-4bit")
    assert card.model_id == name.replace("--", "/")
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
