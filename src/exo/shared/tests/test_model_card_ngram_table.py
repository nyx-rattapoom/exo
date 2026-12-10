"""ModelCard: the optional ``ngram_table`` repo the n-gram table is read from."""

import tomllib
from pathlib import Path

from exo.shared.constants import RESOURCES_DIR
from exo.shared.models.model_cards import ModelCard
from exo.shared.types.common import ModelId

_QWEN4 = (
    Path(RESOURCES_DIR)
    / "inference_model_cards/qwen4/mlx-community--Qwen4-35B-A3B-4bit.toml"
)


def _card(**overrides: object) -> ModelCard:
    base: dict[str, object] = dict(
        model_id="fake-org/tiny-4bit",
        storage_size={"in_bytes": 1},
        n_layers=2,
        hidden_size=32,
        supports_tensor=False,
        tasks=["TextGeneration"],
        backends=["MlxMetal"],
    )
    base.update(overrides)
    return ModelCard.model_validate(base)


def test_a_card_without_ngram_table_reads_the_models_own() -> None:
    card = _card()
    assert card.ngram_table == ""
    assert card.ngram_table_repo() is None


def test_ngram_table_names_another_repo() -> None:
    card = _card(ngram_table="fake-org/tiny-8bit")
    assert card.ngram_table_repo() == ModelId("fake-org/tiny-8bit")
    # the model's own repo is its own table
    assert _card(ngram_table="fake-org/tiny-4bit").ngram_table_repo() is None


def test_the_qwen4_card_reads_the_oq8e_table() -> None:
    card = ModelCard.model_validate(tomllib.loads(_QWEN4.read_text()))
    assert card.ngram_table_repo() == ModelId("mlx-community/Qwen4-35B-A3B-oQ8e-mtp")
