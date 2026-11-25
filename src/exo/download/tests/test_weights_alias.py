"""weights_repo alias: downloads and on-disk status run against the target repo, while
statuses stay keyed by the alias card's own shard."""

from exo.shared.models.model_cards import ModelCard, ModelId, ModelTask
from exo.shared.types.backends import Backend
from exo.shared.types.memory import Memory

UD = "unsloth/Qwen3.6-35B-A3B-UD-MLX-4bit"
LOCAL = "local/Qwen3.6-35B-A3B-UD-MLX-4bit-MTP"


def _card(model_id: str, **overrides: object) -> ModelCard:
    card: dict[str, object] = dict(
        model_id=ModelId(model_id),
        storage_size=Memory.from_mb(100),
        n_layers=40,
        hidden_size=2048,
        supports_tensor=False,
        tasks=[ModelTask.TextGeneration],
        backends=[Backend.MlxMetal],
        vision={
            "image_token_id": 248056,
            "model_type": "qwen3_5_moe",
            "weights_repo": UD,
        },
    )
    card.update(overrides)
    return ModelCard.model_validate(card)


def test_plain_card_is_returned_unchanged() -> None:
    card = _card(UD)
    assert card.weights_card() is card


def test_alias_card_downloads_as_target_repo() -> None:
    card = _card(
        LOCAL, weights_repo=UD, mtp={"draft_tokens": 1, "head_file": "mtp.safetensors"}
    )
    target = card.weights_card()
    assert target.model_id == ModelId(UD)
    assert target.weights_repo == ""
    assert target.mtp is None
    assert target.storage_size == card.storage_size
    # not a vision "sibling" any more: the target repo carries its own tower
    assert target.vision is not None
    assert target.vision.weights_repo == str(target.model_id)
    # the alias card itself is untouched
    assert card.model_id == ModelId(LOCAL)
    assert card.mtp is not None
    assert card.weights_model_id() == ModelId(UD)
