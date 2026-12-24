# pyright: reportPrivateUsage=false, reportUnusedFunction=false
"""The next prefill chunk's n-gram rows, read on a helper thread while the GPU works on the
chunk before it (qwen4_exp._RowsAhead, EXO_NGRAM_PREFETCH): the caches and logits are bit
for bit those of a prefill that reads each chunk's rows itself, whatever the prompt's
length, the cache it continues or the chunks it is read in; a cancelled prompt leaves
nothing behind; an error of the helper thread reaches the caller."""

import functools
import threading
from collections.abc import Callable, Generator
from pathlib import Path
from typing import cast

import mlx.core as mx
import numpy as np
import pytest
from mlx_lm.generate import stream_generate
from mlx_lm.models.cache import KVCache
from mlx_lm.tokenizer_utils import TokenizerWrapper
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from transformers import PreTrainedTokenizerFast

from exo.worker.engines.mlx.generator import generate as generate_module
from exo.worker.engines.mlx.generator.generate import PrefillCancelled, prefill
from exo.worker.engines.mlx.generator.prompt_ahead import announced_prompt
from exo.worker.engines.mlx.models.qwen4 import qwen4_exp
from exo.worker.engines.mlx.models.qwen4.qwen4_exp import (
    FloatArray,
    IntArray,
    NGramTable,
    PLELayer,
)
from exo.worker.engines.mlx.models.qwen4.tests.test_qwen4_exp import (
    EOS,
    _attached_tiny_model,
)
from exo.worker.engines.mlx.types import KVCacheType, Model

CHUNK = 32
HELPER = "ngram-prefetch"


@pytest.fixture(autouse=True)
def _on_the_cpu_in_small_chunks(monkeypatch: pytest.MonkeyPatch) -> Generator[None]:
    monkeypatch.setattr(generate_module, "PREFILL_STEP_SIZE", CHUNK)
    device = mx.default_device()
    # With a GPU, prefill also reads its memory size from the default device's
    # device_info(), and works on a GPU stream of its own
    device_info = mx.device_info()
    monkeypatch.setattr(mx, "device_info", lambda: device_info)
    stream = mx.new_stream(mx.Device(mx.cpu))
    monkeypatch.setattr(generate_module, "generation_stream", stream)
    monkeypatch.setattr(
        generate_module,
        "stream_generate",
        functools.partial(stream_generate, stream=stream),
    )
    mx.set_default_device(mx.cpu)
    try:
        yield
    finally:
        mx.set_default_device(device)


def _tokenizer() -> TokenizerWrapper:
    backend = Tokenizer(WordLevel({"<unk>": 0}, unk_token="<unk>"))
    return TokenizerWrapper(
        PreTrainedTokenizerFast(tokenizer_object=backend, unk_token="<unk>")
    )


class _SpiedTable:
    """Counts the table's reads by thread, and holds or fails the helper's on demand."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch):
        self.helper: list[int] = []  # ids of each read on the helper thread
        self.caller: list[int] = []
        self.gate = threading.Event()  # the helper's reads wait for it
        self.gate.set()
        self.error: Exception | None = None
        read = NGramTable.__call__

        def spy(table: NGramTable, ids: IntArray) -> FloatArray:
            if not threading.current_thread().name.startswith(HELPER):
                self.caller.append(len(ids))
                return read(table, ids)
            self.helper.append(len(ids))
            assert self.gate.wait(20)
            if self.error is not None:
                raise self.error
            return read(table, ids)

        monkeypatch.setattr(NGramTable, "__call__", spy)


@pytest.fixture
def model(tmp_path: Path) -> qwen4_exp.Model:
    return _attached_tiny_model(tmp_path)


@pytest.fixture
def table(monkeypatch: pytest.MonkeyPatch) -> _SpiedTable:
    return _SpiedTable(monkeypatch)


def _ple(model: qwen4_exp.Model) -> PLELayer:
    ple = model.layers[1].ple
    assert ple is not None
    return ple


def _heads(model: qwen4_exp.Model) -> int:
    return _ple(model).ple_embedding.hasher.ngram_heads


def _tokens(length: int, seed: int = 3) -> mx.array:
    tokens = np.random.default_rng(seed).integers(0, 240, size=length)
    tokens[length // 2] = EOS
    return mx.array(tokens)


def _greedy(logits: mx.array) -> mx.array:
    return mx.argmax(logits, axis=-1)


def _read(
    model: qwen4_exp.Model,
    cache: KVCacheType,
    tokens: mx.array,
    progress: Callable[[int, int], None] | None = None,
) -> None:
    prefill(
        cast(Model, cast(object, model)),
        _tokenizer(),
        _greedy,
        tokens,
        cache,
        None,
        progress,
        None,
    )


def _arrays(state: object) -> list[mx.array]:
    if isinstance(state, mx.array):
        return [state]
    if isinstance(state, list | tuple):
        return [a for part in cast(list[object], state) for a in _arrays(part)]
    return []


def _outcome(model: qwen4_exp.Model, prompts: list[mx.array]) -> list[mx.array]:
    """The caches after reading ``prompts`` one after another into one cache, and the
    logits of the next step."""
    cache = cast(KVCacheType, cast(object, model.make_cache()))
    for prompt in prompts:
        _read(model, cache, prompt)
    states = [a for c in cache for a in _arrays(cast(KVCache, c).state)]
    outcome = [*states, model(mx.array([[7]]), cast("list[None]", cache))]
    mx.eval(*outcome)
    return outcome


def _assert_same(got: list[mx.array], expected: list[mx.array]) -> None:
    assert len(got) == len(expected) > 1
    for one, other in zip(got, expected, strict=True):
        assert mx.array_equal(one, other).item()


@pytest.mark.parametrize(
    "lengths",
    [
        [5],  # shorter than a chunk
        [CHUNK],
        [CHUNK + 1],
        [CHUNK + 2],
        [4 * CHUNK + 1],  # the last chunk is full
        [4 * CHUNK + 9],  # and partial
        [CHUNK + 9, 3 * CHUNK + 5],  # the second continues a cached prefix
        [1, 2 * CHUNK + 5],  # a cached prefix shorter than the n-gram context
    ],
)
def test_the_caches_and_logits_are_those_without_prefetch(
    model: qwen4_exp.Model,
    table: _SpiedTable,
    monkeypatch: pytest.MonkeyPatch,
    lengths: list[int],
) -> None:
    prompts = [_tokens(length, seed) for seed, length in enumerate(lengths)]
    monkeypatch.setenv("EXO_NGRAM_PREFETCH", "0")
    plain = _outcome(model, prompts)
    assert table.helper == []
    asked = sum(table.caller)
    table.caller.clear()

    monkeypatch.setenv("EXO_NGRAM_PREFETCH", "1")
    _assert_same(_outcome(model, prompts), plain)
    # Every chunk but a prompt's first was read by the helper, and no row was read twice
    chunks = [
        min(CHUNK, length - 1 - start)
        for length in lengths
        for start in range(CHUNK, length - 1, CHUNK)
    ]
    assert table.helper == [_heads(model) * size for size in chunks]
    assert sum(table.caller) == asked - sum(table.helper)
    assert _ple(model)._ahead is None


@pytest.mark.parametrize("chunks", [[32, 32, 10], [32, 7, 32, 3], [10, 32, 32]])
def test_chunks_that_end_early_use_the_start_of_what_was_read(
    model: qwen4_exp.Model, table: _SpiedTable, chunks: list[int]
) -> None:
    """A turn-boundary checkpoint ends a chunk before its full size."""
    tokens = _tokens(sum(chunks))

    def run(announce: bool) -> list[mx.array]:
        cache = model.make_cache()
        outputs: list[mx.array] = []
        if announce:
            model.announce_prompt(tokens, CHUNK)
        start = 0
        for size in chunks:
            outputs.append(model(tokens[start : start + size][None], cache))
            start += size
        model.forget_prompt()
        mx.eval(*outputs)
        return outputs

    plain = run(announce=False)
    table.caller.clear()
    _assert_same(run(announce=True), plain)
    assert table.caller == [chunks[0] * _heads(model)]  # the rest came from the helper


def test_other_tokens_than_announced_read_their_own_rows(
    model: qwen4_exp.Model, table: _SpiedTable
) -> None:
    tokens, other = _tokens(3 * CHUNK), _tokens(3 * CHUNK, seed=9)

    def run(announce: bool) -> list[mx.array]:
        cache = model.make_cache()
        if announce:
            model.announce_prompt(tokens, CHUNK)
        parts = (tokens[:CHUNK], other[:CHUNK], other[CHUNK : 2 * CHUNK])
        outputs = [model(part[None], cache) for part in parts]
        model.forget_prompt()
        mx.eval(*outputs)
        return outputs

    _assert_same(run(announce=True), run(announce=False))
    assert len(table.helper) == 1  # the announced second chunk, which never came


def test_one_chunk_at_most_is_read_ahead(
    model: qwen4_exp.Model, table: _SpiedTable
) -> None:
    """However long the prompt, the helper starts one read per chunk, as the model reaches
    the chunk before it."""
    started: list[int] = []
    _read(
        model,
        cast(KVCacheType, cast(object, model.make_cache())),
        _tokens(6 * CHUNK + 1),
        lambda processed, total: started.append(len(table.helper)),
    )
    # The callback runs at 0 tokens, then after each chunk; the reads before it at most
    # those of the chunks so far
    assert all(reads <= chunks for chunks, reads in enumerate(started))
    assert set(table.helper) == {CHUNK * _heads(model)}
    assert len(table.helper) == 5


def test_a_cancelled_prompt_leaves_nothing_behind(
    model: qwen4_exp.Model, table: _SpiedTable, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Cancelling doesn't wait for the read under way, and the next prompt is right."""
    prompt = _tokens(3 * CHUNK + 5, seed=8)
    monkeypatch.setenv("EXO_NGRAM_PREFETCH", "0")
    plain = _outcome(model, [prompt])
    monkeypatch.setenv("EXO_NGRAM_PREFETCH", "1")

    def cancel(processed: int, total: int) -> None:
        if processed:
            raise PrefillCancelled

    table.gate.clear()  # the helper is stuck in its read
    with pytest.raises(PrefillCancelled):
        _read(
            model,
            cast(KVCacheType, cast(object, model.make_cache())),
            _tokens(4 * CHUNK),
            cancel,
        )
    assert not table.gate.is_set()
    assert _ple(model)._ahead is None
    table.gate.set()
    _assert_same(_outcome(model, [prompt]), plain)


def test_an_error_of_the_helper_reaches_the_caller(
    model: qwen4_exp.Model, table: _SpiedTable, monkeypatch: pytest.MonkeyPatch
) -> None:
    prompt = _tokens(3 * CHUNK + 5)
    monkeypatch.setenv("EXO_NGRAM_PREFETCH", "0")
    plain = _outcome(model, [prompt])
    monkeypatch.setenv("EXO_NGRAM_PREFETCH", "1")
    table.error = OSError("disk gone")
    with pytest.raises(OSError, match="disk gone"):
        _outcome(model, [prompt])
    assert _ple(model)._ahead is None
    table.error = None
    _assert_same(_outcome(model, [prompt]), plain)


def test_an_error_nobody_waits_for_is_logged(
    model: qwen4_exp.Model, table: _SpiedTable
) -> None:
    from exo.worker.runner.bootstrap import logger

    logged: list[str] = []
    sink = logger.add(logged.append, level="WARNING", format="{message}")
    try:
        table.error = OSError("disk gone")
        table.gate.clear()
        tokens = _tokens(2 * CHUNK)
        with announced_prompt(cast(Model, cast(object, model)), tokens, CHUNK):
            mx.eval(model(tokens[:CHUNK][None], model.make_cache()))
        table.gate.set()
        reader = _ple(model)._ahead_reader
        assert reader is not None
        reader.shutdown(wait=True)
    finally:
        logger.remove(sink)
    assert any("disk gone" in line for line in logged)


def test_models_without_the_hook_are_left_alone() -> None:
    plain = cast(Model, object())
    with announced_prompt(plain, _tokens(4), 2):
        pass
