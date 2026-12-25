"""A chat's pictures are encoded one at a time and each is remembered on its own; Kimi's
stay together."""

import base64
import importlib
import io
from typing import cast

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest
from mlx.utils import tree_map
from PIL import Image

from exo.shared.models.model_cards import VisionCardConfig
from exo.shared.types.common import ModelId
from exo.shared.types.text_generation import Base64Image
from exo.worker.engines.mlx import vision


def _png(picture: Image.Image) -> Base64Image:
    data = io.BytesIO()
    picture.save(data, "PNG")
    return Base64Image(base64.b64encode(data.getvalue()).decode())


def _picture(shade: int, width: int = 4, height: int = 2) -> Base64Image:
    return _png(Image.new("RGB", (width, height), (shade, shade, shade)))


class _Encoder:
    """Each picture's features are its shade, one row per pixel column."""

    def __init__(self) -> None:
        self.calls: list[int] = []
        self.fails_on_call: int | None = None

    def encode_images(self, images: list[Base64Image]) -> tuple[mx.array, list[int]]:
        if len(self.calls) == self.fails_on_call:
            raise RuntimeError("stopped")
        self.calls.append(len(images))
        pictures = [vision.decode_base64_image(image) for image in images]
        rows = [
            mx.full((p.width, 3), float(p.tobytes()[0]), mx.float32) for p in pictures
        ]
        return mx.concatenate(rows), [p.width for p in pictures]


def _processor(
    monkeypatch: pytest.MonkeyPatch, processor_repo: str | None = None
) -> tuple[vision.VisionProcessor, _Encoder]:
    encoder = _Encoder()

    def make(*_: object) -> _Encoder:
        return encoder

    monkeypatch.setattr(vision, "VisionEncoder", make)
    config = VisionCardConfig(
        image_token_id=1,
        model_type="x",
        weights_repo="x/y",
        processor_repo=processor_repo,
    )
    return vision.VisionProcessor(config, ModelId("x/y"), False), encoder


def _features(
    processor: vision.VisionProcessor, images: list[Base64Image]
) -> tuple[mx.array, list[int]]:
    return processor._image_features(images)  # pyright: ignore[reportPrivateUsage]


def _kept(processor: vision.VisionProcessor) -> int:
    return len(processor._feature_cache)  # pyright: ignore[reportPrivateUsage]


def test_only_new_pictures_are_encoded_each_alone(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    processor, encoder = _processor(monkeypatch)
    first, second, third = _picture(10), _picture(20, width=6), _picture(30)
    _features(processor, [first, second])
    assert encoder.calls == [1, 1]
    features, counts = _features(processor, [first, second, third])
    assert encoder.calls == [1, 1, 1]
    together, expected_counts = _Encoder().encode_images([first, second, third])
    assert counts == expected_counts == [4, 6, 4]
    assert bool(mx.array_equal(features, together))


def test_the_size_is_part_of_the_key(monkeypatch: pytest.MonkeyPatch) -> None:
    processor, encoder = _processor(monkeypatch)
    _, counts = _features(processor, [_picture(5, 4, 2), _picture(5, 2, 4)])
    assert counts == [4, 2] and encoder.calls == [1, 1]


def test_a_long_chat_keeps_its_own_pictures(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(vision, "FEATURE_CACHE_ENTRIES", 2)
    processor, encoder = _processor(monkeypatch)
    pictures = [_picture(shade) for shade in range(4)]
    _features(processor, pictures)
    _features(processor, pictures)
    assert len(encoder.calls) == 4
    _features(processor, [_picture(9)])  # back to the limit, the oldest go first
    assert _kept(processor) == 2
    _features(processor, [pictures[3]])
    assert len(encoder.calls) == 5
    _features(processor, [pictures[0]])
    assert len(encoder.calls) == 6


def test_a_stopped_request_keeps_only_finished_pictures(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(vision, "FEATURE_CACHE_ENTRIES", 2)
    processor, encoder = _processor(monkeypatch)
    _features(processor, [_picture(8), _picture(9)])
    pictures = [_picture(10), _picture(20, width=6)]
    encoder.fails_on_call = 3
    with pytest.raises(RuntimeError, match="stopped"):
        _features(processor, pictures)
    assert _kept(processor) == 2
    encoder.fails_on_call = None
    features, counts = _features(processor, pictures)
    assert encoder.calls == [1, 1, 1, 1]  # only the unfinished one was left to do
    together, expected_counts = _Encoder().encode_images(pictures)
    assert counts == expected_counts and bool(mx.array_equal(features, together))


def test_a_picture_that_fails_to_compute_is_not_remembered(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    processor, encoder = _processor(monkeypatch)
    compute = mx.eval

    def stopped(*_: object) -> None:
        raise RuntimeError("stopped")

    monkeypatch.setattr(mx, "eval", stopped)
    with pytest.raises(RuntimeError, match="stopped"):
        _features(processor, [_picture(10)])
    assert _kept(processor) == 0
    monkeypatch.setattr(mx, "eval", compute)
    _features(processor, [_picture(10)])
    assert encoder.calls == [1, 1] and _kept(processor) == 1


def test_kimi_pictures_stay_together(monkeypatch: pytest.MonkeyPatch) -> None:
    processor, encoder = _processor(monkeypatch, processor_repo="x/processor")
    pictures = [_picture(10), _picture(20, width=6)]
    features, counts = _features(processor, pictures)
    _features(processor, pictures)
    assert encoder.calls == [2] and _kept(processor) == 1
    together, expected_counts = _Encoder().encode_images(pictures)
    assert counts == expected_counts and bool(mx.array_equal(features, together))


@pytest.mark.parametrize("dtype", [mx.float32, mx.bfloat16])
def test_gemma4_pictures_are_the_same_alone_and_together(dtype: mx.Dtype) -> None:
    """mlx-vlm's own Gemma 4 tower and image processor, small, with random weights."""
    config = importlib.import_module("mlx_vlm.models.gemma4.config")
    tower_module = importlib.import_module("mlx_vlm.models.gemma4.vision")
    processing = importlib.import_module("mlx_vlm.models.gemma4.processing_gemma4")
    mx.random.seed(0)
    small = config.VisionConfig(  # pyright: ignore[reportAny]
        num_hidden_layers=2,
        hidden_size=64,
        intermediate_size=128,
        num_attention_heads=4,
        num_key_value_heads=4,
        head_dim=16,
        position_embedding_size=128,
    )
    tower = cast(nn.Module, tower_module.VisionModel(small))  # pyright: ignore[reportAny]

    def weight(like: mx.array) -> mx.array:
        return (mx.random.normal(like.shape) * 0.03).astype(dtype)

    tower.update(cast(dict[str, object], tree_map(weight, tower.parameters())))

    model_id = ModelId("x/y")
    card = VisionCardConfig(image_token_id=1, model_type="gemma4", weights_repo="x/y")
    processor = vision.VisionProcessor(card, model_id, False)
    encoder = processor._encoder  # pyright: ignore[reportPrivateUsage]
    encoder._vision_tower = tower  # pyright: ignore[reportPrivateUsage]
    encoder._processor = processing.Gemma4ImageProcessor(max_soft_tokens=70)  # pyright: ignore[reportPrivateUsage,reportAny]
    encoder._loaded = True  # pyright: ignore[reportPrivateUsage]

    draw = np.random.default_rng(0)
    pictures = [
        _png(Image.fromarray(draw.integers(0, 255, (height, width, 3), np.uint8)))
        for width, height in ((96, 64), (64, 64), (96, 64))
    ]
    together, expected_counts = encoder.encode_images(pictures)
    features, counts = _features(processor, pictures)
    assert counts == expected_counts and len(counts) == 3
    assert features.dtype == dtype and bool(mx.array_equal(features, together))


def test_qwen_pictures_are_the_same_alone_and_together() -> None:
    """mlx-vlm's own Qwen 3.5 tower (the one Qwen4 runs), small, with random weights, and
    transformers' Qwen2-VL image processor: the batched grid_thw path, where all pictures
    go through the tower in one call. Within a tolerance, not to the bit: matmul rounding
    depends on the number of rows, so on MLX's CPU backend alone and together differ in
    the last bits (float32, about 2e-7). Two different pictures differ by far more."""
    config = importlib.import_module("mlx_vlm.models.qwen3_5.config")
    tower_module = importlib.import_module("mlx_vlm.models.qwen3_5.vision")
    processing = importlib.import_module(
        "transformers.models.qwen2_vl.image_processing_pil_qwen2_vl"
    )
    mx.random.seed(0)
    small = config.VisionConfig(  # pyright: ignore[reportAny]
        depth=2,
        hidden_size=64,
        intermediate_size=128,
        out_hidden_size=32,
        num_heads=4,
        num_position_embeddings=64,
    )
    tower = cast(nn.Module, tower_module.VisionModel(small))  # pyright: ignore[reportAny]

    def weight(like: mx.array) -> mx.array:
        return mx.random.normal(like.shape) * 0.03

    tower.update(cast(dict[str, object], tree_map(weight, tower.parameters())))

    card = VisionCardConfig(image_token_id=1, model_type="qwen3_5", weights_repo="x/y")
    processor = vision.VisionProcessor(card, ModelId("x/y"), False)
    encoder = processor._encoder  # pyright: ignore[reportPrivateUsage]
    encoder._vision_tower = tower  # pyright: ignore[reportPrivateUsage]
    encoder._processor = processing.Qwen2VLImageProcessorPil()  # pyright: ignore[reportPrivateUsage,reportAny]
    encoder._loaded = True  # pyright: ignore[reportPrivateUsage]

    draw = np.random.default_rng(0)

    def random_picture(width: int, height: int) -> Base64Image:
        return _png(
            Image.fromarray(draw.integers(0, 255, (height, width, 3), np.uint8))
        )

    pictures = [random_picture(w, h) for w, h in ((56, 56), (84, 56), (112, 84))]
    together, expected_counts = encoder.encode_images(pictures)
    features, counts = _features(processor, pictures)
    assert counts == expected_counts == [4, 6, 12]
    assert features.shape == together.shape == (sum(counts), 32)
    assert features.dtype == together.dtype == mx.float32
    tolerance = 1e-5
    assert mx.max(mx.abs(features - together)).item() < tolerance

    other, _ = encoder.encode_images([random_picture(56, 56)])
    assert mx.max(mx.abs(features[: counts[0]] - other)).item() > 100 * tolerance
