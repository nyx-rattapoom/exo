import contextlib
import functools
import math
import time
import uuid
from collections.abc import Sequence
from types import TracebackType
from typing import Callable, Generator, cast, get_args

import mlx.core as mx
import numpy as np
from mlx_lm.generate import (
    generation_stream,
    maybe_quantize_kv_cache,
    stream_generate,
)
from mlx_lm.models.cache import ArraysCache
from mlx_lm.sample_utils import make_logits_processors, make_sampler
from mlx_lm.tokenizer_utils import TokenizerWrapper

from exo.api.types import (
    CompletionTokensDetails,
    FinishReason,
    GenerationStats,
    PromptTokensDetails,
    TopLogprobItem,
    Usage,
)
from exo.shared.types.common import ModelId
from exo.shared.types.memory import Memory
from exo.shared.types.text_generation import (
    InputMessage,
    InputMessageContent,
    TextGenerationTaskParams,
)
from exo.shared.types.worker.runner_response import (
    GenerationResponse,
)
from exo.worker.engines.mlx.cache import (
    KEEP_REPLY,
    REPLY_PROBE,
    TURN_CHECKPOINT_ROOT_MIN,
    TURN_CHECKPOINTS,
    CacheSnapshot,
    KVPrefixCache,
    SnapshotKind,
    TurnCheckpoint,
    cache_length,
    chunk_sizes,
    continues_entry,
    copy_snapshot_entry,
    encode_prompt,
    has_non_kv_caches,
    is_non_trimmable_cache_entry,
    make_kv_cache,
    settle_prefill_snapshots,
    snapshot_ssm_states,
    turn_boundary_checkpoints,
)
from exo.worker.engines.mlx.cache_copy import detached_copy
from exo.worker.engines.mlx.constants import (
    DEFAULT_TOP_LOGPROBS,
    KV_BITS,
    KV_GROUP_SIZE,
    MAX_TOKENS,
)
from exo.worker.engines.mlx.generator.draws import draws_by_place, in_order
from exo.worker.engines.mlx.generator.forced_tool_call import forced_tool_call
from exo.worker.engines.mlx.generator.mtp_overlap import (
    mtp_overlap_stream_generate,
)
from exo.worker.engines.mlx.generator.mtp_speculative import (
    mtp_decode_mode,
)
from exo.worker.engines.mlx.generator.mtp_speculative import (
    mtp_stream_generate as qwen4_exp_mtp_stream_generate,
)
from exo.worker.engines.mlx.generator.prompt_ahead import announced_prompt
from exo.worker.engines.mlx.generator.remote_prefill import remote_prefill
from exo.worker.engines.mlx.memory_peak import get_peak_memory, reset_peak_memory
from exo.worker.engines.mlx.models.registry import keeps_think_tags, model_type_of
from exo.worker.engines.mlx.mtp.decode import (
    HeadPrimer,
    get_runtime,
    mtp_stream_generate,
    prime_during_prefill,
)
from exo.worker.engines.mlx.prefill_chunks import ChunkCostTracker, ChunkSizing
from exo.worker.engines.mlx.sharding.pipeline import (
    PipelineFirstLayer,
    PipelineLastLayer,
    clear_prefill_sends,
    flush_prefill_sends,
    set_pipeline_prefill,
    set_pipeline_queue_sends,
)
from exo.worker.engines.mlx.types import KVCacheType, Model, SnapshotCache
from exo.worker.engines.mlx.utils_mlx import (
    PrefillChunkMeter,
    PrefillMemoryLimit,
    agree_prefill_chunk,
    apply_chat_template,
    fix_unmatched_think_end_tokens,
    mx_barrier,
    propose_prefill_chunk,
    system_prompt_token_count,
)
from exo.worker.engines.mlx.vision import (
    MediaRegion,
    VisionProcessor,
    VisionResult,
    get_inner_model,
    prepare_vision,
)
from exo.worker.runner.bootstrap import logger
from exo.worker.runner.context_length import check_context_length

REMOTE_PREFILL_MIN_TOKENS = 1000
# Tokens prefill reads at once (pipeline prefill: per pipeline_chunk_size); a prompt this
# long or longer prefills through the pipeline
PREFILL_STEP_SIZE = 4096
# What this runner's prefill chunks cost, measured while it prefills with chunk sizing on
# (prefill_chunks, EXO_PREFILL_ADAPTIVE_CHUNKS)
_chunk_costs = ChunkCostTracker()
# A prompt with fewer restored tokens gets a prefix cache entry of its own
MIN_PREFIX_HIT_TO_UPDATE = 1000


@contextlib.contextmanager
def patch_embed_tokens(
    model: Model,
    embeddings: mx.array,
    start_offset: int = 0,
    token_count: int = 0,
    image_token_id: int | None = None,
) -> Generator[None]:
    inner = get_inner_model(model)  # type: ignore
    original_embed = inner.embed_tokens  # type: ignore
    end_offset = start_offset + token_count
    offset = [start_offset]

    def _inject(input_ids: mx.array) -> mx.array:
        chunk_start = offset[0]
        chunk_len = input_ids.shape[-1]
        chunk_end = chunk_start + chunk_len
        offset[0] = chunk_end

        # The injection window is [start_offset, end_offset).
        if chunk_end <= start_offset or chunk_start >= end_offset:
            return original_embed(input_ids)  # type: ignore

        # Mixed chunk: splice the pre-computed embeddings for the overlap
        # into `original_embed(input_ids)` for any text-only fringes.
        overlap_start = max(chunk_start, start_offset)
        overlap_end = min(chunk_end, end_offset)
        dst_start = overlap_start - chunk_start
        dst_end = overlap_end - chunk_start
        text_embeds: mx.array = original_embed(input_ids)  # type: ignore
        return mx.concatenate(
            [
                text_embeds[:, :dst_start, :],
                embeddings[:, overlap_start:overlap_end, :],
                text_embeds[:, dst_end:, :],
            ],
            axis=1,
        )

    for attr in dir(original_embed):  # type: ignore
        if not attr.startswith("_") and not hasattr(_inject, attr):
            with contextlib.suppress(AttributeError, TypeError):
                setattr(_inject, attr, getattr(original_embed, attr))  # type: ignore
    # For callers that embed tokens outside the forward (qwen4_exp's MTP head): calling
    # _inject again would move the offset and splice the next chunk from the wrong rows.
    _inject.__wrapped__ = original_embed  # type: ignore

    inner.embed_tokens = _inject

    # Gemma 4 (e2b/e4b) has a second, independent embedding table that produces
    # per-layer conditioning signals via self.embed_tokens_per_layer(input_ids).
    # The injected vision embeddings live in the main residual stream only, so
    # if image_token_id positions are passed through as-is the per-layer table
    # produces garbage signals at those positions (the `<image>` token was never
    # trained to have meaningful per-layer inputs).
    original_per_layer = getattr(inner, "embed_tokens_per_layer", None)  # type: ignore
    if original_per_layer is not None and image_token_id is not None:

        def _clean_per_layer(input_ids: mx.array) -> mx.array:
            clean_ids = mx.where(
                input_ids == image_token_id, mx.zeros_like(input_ids), input_ids
            )
            return original_per_layer(clean_ids)  # type: ignore

        inner.embed_tokens_per_layer = _clean_per_layer

    try:
        yield
    finally:
        inner.embed_tokens = original_embed
        if original_per_layer is not None and image_token_id is not None:
            inner.embed_tokens_per_layer = original_per_layer


_TURN_TOKEN = "<|im_start|>"
_SYSTEM_ROLE_TOKEN = "system"


def _vocab_id(tokenizer: TokenizerWrapper, token: str) -> int | None:
    """The id of ``token`` as one vocabulary entry, or None if the tokenizer has none."""
    token_id = cast(object, tokenizer.convert_tokens_to_ids(token))  # type: ignore
    if not isinstance(token_id, int) or token_id < 0:
        return None
    # An unknown token converts to the unk id
    if tokenizer.convert_ids_to_tokens(token_id) != token:  # type: ignore
        return None
    return token_id


def plan_turn_checkpoints(
    tokenizer: TokenizerWrapper,
    all_prompt_tokens: mx.array,
    start: int,
    cache: KVCacheType,
    prefix_cache: KVPrefixCache | None = None,
    matched_index: int | None = None,
) -> list[TurnCheckpoint] | None:
    """The turn-boundary checkpoints of a prefill of ``all_prompt_tokens`` from
    ``start`` (positions relative to start), or None where they don't apply: turned off,
    a cache without recurrent (ArraysCache) state, or a tokenizer without <|im_start|>.
    When ``cache`` was restored from entry ``matched_index`` of ``prefix_cache`` at its
    pinned root, the snapshot at start is the root of the entry this prefill makes.

    Prefill keeps the state of all but the last two prompt tokens (the tail), so the
    checkpoints lie before that."""
    if not TURN_CHECKPOINTS or not any(isinstance(c, ArraysCache) for c in cache):
        return None
    turn_token = _vocab_id(tokenizer, _TURN_TOKEN)
    if turn_token is None:
        return None
    found = turn_boundary_checkpoints(
        np.asarray(all_prompt_tokens, dtype=np.int64),
        start,
        len(all_prompt_tokens) - 2,
        turn_token,
        TURN_CHECKPOINT_ROOT_MIN,
        system_token=_vocab_id(tokenizer, _SYSTEM_ROLE_TOKEN),
    )
    root = (
        [TurnCheckpoint(0, "root")]
        if prefix_cache is not None
        and prefix_cache.is_root_restore(matched_index, start)
        else []
    )
    return root + [TurnCheckpoint(c.position - start, c.kind) for c in found]


class PrefillCancelled(BaseException):
    """Raised when prefill is cancelled via the progress callback."""


def _has_pipeline_communication_layer(model: Model):
    for layer in model.layers:
        if isinstance(layer, (PipelineFirstLayer, PipelineLastLayer)):
            return True
    return False


def pipeline_chunk_size(prefill_step_size: int, group: mx.distributed.Group) -> int:
    """The chunk pipeline prefill reads a prompt in by default: the step over the ranks
    (up to 4), so each rank's share of a chunk is about what one device reads at once."""
    return prefill_step_size // min(4, group.size())


def pipeline_parallel_prefill(
    model: Model,
    prompt: mx.array,
    prompt_cache: KVCacheType,
    prefill_step_size: int,
    kv_group_size: int | None,
    kv_bits: int | None,
    prompt_progress_callback: Callable[[int, int], None],
    distributed_prompt_progress_callback: Callable[[], None] | None,
    group: mx.distributed.Group,
    stops: Sequence[int] = (),
    chunk_size: int | None = None,
) -> None:
    """Prefill the KV cache for pipeline parallel with overlapping stages.

    Each rank processes the full prompt through its real cache, offset by leading
    and trailing dummy iterations.

    Total iterations per rank = N_real_chunks + world_size - 1:
      - rank r leading dummies  (skip_pipeline_io, throwaway cache)
      - N_real_chunks real      (pipeline IO active, real cache)
      - (world_size-1-r) trailing dummies (skip_pipeline_io, throwaway cache)

    e.g.
    Timeline (2 ranks, 3 chunks of 10240 tokens @ step=4096):
        iter 0: R0 real[0:4096]     R1 dummy
        iter 1: R0 real[4096:8192]  R1 real[0:4096]
        iter 2: R0 real[8192:10240] R1 real[4096:8192]
        iter 3: R0 dummy            R1 real[8192:10240]

    This function is designed to match mlx_lm's stream_generate exactly in terms of
    side effects (given the same prefill step size)

    A chunk also ends at every position in ``stops`` (turn-boundary checkpoints).
    ``chunk_size`` (every rank's agreed chunk) replaces
    ``pipeline_chunk_size(prefill_step_size, group)``.
    """
    prefill_step_size = (
        chunk_size
        if chunk_size is not None
        else pipeline_chunk_size(prefill_step_size, group)
    )

    quantize_cache_fn: Callable[..., None] = functools.partial(
        maybe_quantize_kv_cache,
        quantized_kv_start=0,
        kv_group_size=kv_group_size,
        kv_bits=kv_bits,
    )

    _prompt_cache: KVCacheType = prompt_cache
    rank = group.rank()
    world_size = group.size()

    # Build list of real prompt chunk sizes
    total = len(prompt)
    real_chunk_sizes = chunk_sizes(total - 1, prefill_step_size, stops)
    n_real = len(real_chunk_sizes)

    # Each rank does: [rank leading dummies] [N real chunks] [world_size-1-rank trailing dummies]
    n_leading = rank
    n_trailing = world_size - 1 - rank
    n_total = n_leading + n_real + n_trailing

    t_start = time.perf_counter()
    processed = 0
    logger.info(
        f"[R{rank}] Pipeline prefill: {n_real} real + {n_leading} leading + {n_trailing} trailing = {n_total} iterations"
    )
    clear_prefill_sends()

    # Initial callback matching generate_step
    prompt_progress_callback(0, total)

    try:
        with mx.stream(generation_stream):
            for _ in range(n_leading):
                if distributed_prompt_progress_callback is not None:
                    distributed_prompt_progress_callback()

            for i in range(n_real):
                chunk_size = real_chunk_sizes[i]
                model(
                    prompt[processed : processed + chunk_size][None],
                    cache=_prompt_cache,
                )
                quantize_cache_fn(_prompt_cache)
                processed += chunk_size

                if distributed_prompt_progress_callback is not None:
                    distributed_prompt_progress_callback()

                flush_prefill_sends()

                prompt_progress_callback(processed, total)

            for _ in range(n_trailing):
                if distributed_prompt_progress_callback is not None:
                    distributed_prompt_progress_callback()

    finally:
        clear_prefill_sends()

    # Post-loop: process remaining 1 token + add +1 entry to match stream_generate.
    for _ in range(2):
        with mx.stream(generation_stream):
            model(prompt[-1:][None], cache=_prompt_cache)
            quantize_cache_fn(_prompt_cache)
        flush_prefill_sends()

    assert _prompt_cache is not None
    with mx.stream(generation_stream):
        mx.eval([c.state for c in _prompt_cache])  # type: ignore

    # Final callback matching generate_step
    prompt_progress_callback(total, total)

    logger.info(
        f"[R{rank}] Prefill: {n_real} real + {n_leading}+{n_trailing} dummy iterations, "
        f"Processed {processed} tokens in {(time.perf_counter() - t_start) * 1000:.1f}ms"
    )


def _read_in_chunks(
    model: Model,
    tokens: mx.array,
    cache: KVCacheType,
    sizes: Sequence[int],
    on_progress: Callable[[int], None],
) -> None:
    """Run the model over ``tokens`` in chunks of ``sizes``, as mlx-lm's generate_step
    reads a prompt's chunks, reporting the tokens read (0 first, then after each chunk)."""
    on_progress(0)
    processed = 0
    with mx.stream(generation_stream):
        for size in sizes:
            model(tokens[processed : processed + size][None], cache=cache)
            maybe_quantize_kv_cache(
                cache,
                quantized_kv_start=0,
                kv_group_size=KV_GROUP_SIZE,
                kv_bits=KV_BITS,
            )
            mx.eval([c.state for c in cache])  # type: ignore
            processed += size
            on_progress(processed)
            mx.clear_cache()


def prefill(
    model: Model,
    tokenizer: TokenizerWrapper,
    sampler: Callable[[mx.array], mx.array],
    prompt_tokens: mx.array,
    cache: KVCacheType,
    group: mx.distributed.Group | None,
    on_prefill_progress: Callable[[int, int], None] | None,
    distributed_prompt_progress_callback: Callable[[], None] | None,
    checkpoints: Sequence[TurnCheckpoint] | None = None,
    mtp_hidden_at: Callable[[int], mx.array | None] | None = None,
) -> tuple[float, int, list[CacheSnapshot]]:
    """Prefill the KV cache with prompt tokens.

    This runs the model over the prompt tokens to populate the cache,
    then trims off the extra generated token.

    ``checkpoints`` (turn-boundary checkpoints; positions relative to prompt_tokens):
    a chunk ends at each, and its snapshot (and the prompt tail's) is tagged with its
    kind. None leaves the chunks and snapshots as they were. ``mtp_hidden_at(n)`` gives
    the MTP head's input at cache position n - 1 to keep with the snapshot at n.

    Returns:
        (tokens_per_sec, num_tokens, snapshots)
    """
    num_tokens = len(prompt_tokens)
    if num_tokens == 0:
        return 0.0, 0, []

    logger.debug(f"Prefilling {num_tokens} tokens...")
    start_time = time.perf_counter()
    has_ssm = has_non_kv_caches(cache)
    snapshots: list[CacheSnapshot] = []
    # Stops strictly inside the chunked part (prefill reads the last token separately)
    kind_at: dict[int, SnapshotKind] = {
        c.position: c.kind
        for c in checkpoints or ()
        if has_ssm and 0 <= c.position < num_tokens - 1
    }
    stops = [position for position in sorted(kind_at) if position > 0]

    memory_limit = PrefillMemoryLimit.from_environment()
    sizing = ChunkSizing.from_environment()
    meter: PrefillChunkMeter | None = None

    # TODO(evan): kill the callbacks/runner refactor
    def progress_callback(processed: int, total: int) -> None:
        memory_limit.refresh()
        elapsed = time.perf_counter() - start_time
        tok_per_sec = processed / elapsed if elapsed > 0 else 0
        logger.debug(
            f"Prefill progress: {processed}/{total} tokens ({tok_per_sec:.1f} tok/s)"
        )
        if has_ssm and checkpoints is None:
            snapshots.append(snapshot_ssm_states(cache))
            settle_prefill_snapshots(snapshots, tagged=False)
        elif has_ssm:
            position = cache_length(cache)
            # The stops' read hands over to stream_generate at the last stop, which
            # reports that position again
            if not snapshots or snapshots[-1].token_count != position:
                snapshot = snapshot_ssm_states(cache)
                snapshot.kind = kind_at.get(processed, "chunk")
                if mtp_hidden_at is not None:
                    hidden = mtp_hidden_at(position)
                    if hidden is not None:
                        # A copy, not a view that would keep the chunk's array
                        snapshot.mtp_hidden = detached_copy(hidden)
                snapshots.append(snapshot)
                settle_prefill_snapshots(snapshots, tagged=True)

        if meter is not None:
            meter.chunk_read(processed)

        if on_prefill_progress is not None:
            on_prefill_progress(processed, total)

    def combined_progress_callback(processed: int, total: int) -> None:
        if distributed_prompt_progress_callback is not None:
            distributed_prompt_progress_callback()
        progress_callback(processed, total)

    set_pipeline_prefill(model, is_prefill=True)

    is_pipeline = _has_pipeline_communication_layer(model)

    prefill_step_size = PREFILL_STEP_SIZE
    use_pipeline = is_pipeline and num_tokens >= prefill_step_size
    if use_pipeline:
        assert group is not None, "Pipeline prefill requires a distributed group"
        fixed_chunk = pipeline_chunk_size(prefill_step_size, group)
    else:
        fixed_chunk = prefill_step_size

    # The batch's next decode step may still be running: let it finish before this prefill's
    # collectives, as for the batch's own prompts (see opt_batch_gen._prompt_after_decode_step)
    mx.synchronize(generation_stream)
    # Every rank's chunk proposal, gathered: also the barrier that starts the prefill
    chunk = agree_prefill_chunk(
        propose_prefill_chunk(sizing, _chunk_costs.cost, fixed_chunk, num_tokens),
        fixed_chunk,
        group,
    )
    if sizing.enabled:
        logger.info(f"Starting prefill in chunks of {chunk} tokens")
        meter = PrefillChunkMeter()
    else:
        logger.info("Starting prefill")

    try:
        # The last token is read on its own, after the chunks
        with memory_limit, announced_prompt(model, prompt_tokens[:-1], chunk):
            if use_pipeline:
                set_pipeline_queue_sends(model, queue_sends=True)
                assert group is not None
                pipeline_parallel_prefill(
                    model=model,
                    prompt=prompt_tokens,
                    prompt_cache=cache,
                    prefill_step_size=prefill_step_size,
                    kv_group_size=KV_GROUP_SIZE,
                    kv_bits=KV_BITS,
                    prompt_progress_callback=progress_callback,
                    distributed_prompt_progress_callback=distributed_prompt_progress_callback,
                    group=group,
                    stops=stops,
                    chunk_size=chunk,
                )
            else:
                read_to = 0

                def resumed_progress_callback(processed: int, total: int) -> None:
                    combined_progress_callback(processed + read_to, total + read_to)

                if stops:
                    # Up to the last stop here, in chunks that end at the stops (as
                    # stream_generate reads its chunks), then the rest in stream_generate
                    read_to = stops[-1]
                    _read_in_chunks(
                        model,
                        prompt_tokens[:read_to],
                        cache,
                        chunk_sizes(read_to, chunk, stops),
                        lambda processed: combined_progress_callback(
                            processed, num_tokens
                        ),
                    )
                # Use max_tokens=1 because max_tokens=0 does not work.
                # We just throw away the generated token - we only care about filling the cache
                for _ in stream_generate(
                    model=model,
                    tokenizer=tokenizer,
                    prompt=prompt_tokens[read_to:],
                    max_tokens=1,
                    sampler=sampler,
                    prompt_cache=cache,
                    prefill_step_size=chunk,
                    kv_group_size=KV_GROUP_SIZE,
                    kv_bits=KV_BITS,
                    prompt_progress_callback=resumed_progress_callback,
                ):
                    break  # Stop after first iteration - cache is now filled
    except PrefillCancelled:
        set_pipeline_queue_sends(model, queue_sends=False)
        set_pipeline_prefill(model, is_prefill=False)
        raise

    set_pipeline_queue_sends(model, queue_sends=False)
    set_pipeline_prefill(model, is_prefill=False)
    if meter is not None:
        _chunk_costs.record(meter.samples, chunk)

    # stream_generate added 1 extra generated token to the cache, so we should trim it.
    # Because of needing to roll back arrays cache, we will generate on 2 tokens so trim 1 more.
    pre_gen = snapshots[-2] if has_ssm else None
    if pre_gen is not None and checkpoints is not None and pre_gen.kind == "chunk":
        pre_gen.kind = "tail"
    for i, c in enumerate(cache):
        non_trimmable = is_non_trimmable_cache_entry(c)
        if has_ssm and non_trimmable:
            assert pre_gen is not None
            restored = copy_snapshot_entry(pre_gen.states[i])
            if restored is not None:
                cache[i] = restored  # type: ignore
        else:
            assert not non_trimmable and not isinstance(c, SnapshotCache)
            c.trim(2)

    elapsed = time.perf_counter() - start_time
    tokens_per_sec = num_tokens / elapsed if elapsed > 0 else 0.0
    logger.debug(
        f"Prefill complete: {num_tokens} tokens in {elapsed:.2f}s "
        f"({tokens_per_sec:.1f} tok/s)"
    )
    # Exclude the last snapshot
    return tokens_per_sec, num_tokens, snapshots[:-1] if snapshots else []


def _mtp_hidden_source(
    model: Model,
    primer: HeadPrimer | None,
    caches: KVCacheType,
    start: int,
    start_hidden: mx.array | None,
) -> Callable[[int], mx.array | None] | None:
    """What prefill keeps with a snapshot at n tokens for the MTP head: the trunk's
    final hidden at n - 1 (Qwen3.5-arch head, primed during prefill), or the streams at
    n - 1 the qwen4_exp head keeps (its stage only); None without a head. At ``start``
    (the restore position) it is ``start_hidden``, the one kept with the restored
    snapshot."""
    stream_at = cast(
        Callable[[KVCacheType, int], mx.array | None] | None,
        getattr(model, "spec_stream_at", None),
    )
    if primer is None and stream_at is None:
        return None

    def hidden_at(position: int) -> mx.array | None:
        if position == start and start_hidden is not None:
            return start_hidden
        if primer is not None:
            return primer.last_hidden
        assert stream_at is not None
        return stream_at(caches, position - 1)

    return hidden_at


def warmup_inference(
    model: Model,
    tokenizer: TokenizerWrapper,
    group: mx.distributed.Group | None,
    model_id: ModelId,
) -> int:
    logger.info(f"warming up inference for instance: {model_id}")

    content = InputMessageContent(
        "Prompt to warm up the inference engine. Repeat this."
    )

    warmup_task_params = TextGenerationTaskParams(
        model=model_id,
        input=[InputMessage(role="user", content=content)],
        max_output_tokens=50,
        temperature=0.0,
    )

    warmup_prompt = apply_chat_template(
        tokenizer=tokenizer,
        task_params=warmup_task_params,
        model_type=model_type_of(model),
    )

    tokens_generated = 0

    mx_barrier(group)

    logger.info("Generating warmup tokens")

    t = time.monotonic()

    for _r in mlx_generate(
        model=model,
        tokenizer=tokenizer,
        task=warmup_task_params,
        prompt=warmup_prompt,
        kv_prefix_cache=None,
        group=group,
    ):
        tokens_generated += 1

    check_for_cancel_every = min(
        math.ceil(tokens_generated / min(time.monotonic() - t, 0.001)), 100
    )

    mx_barrier(group)

    logger.info(f"warmed up by generating {tokens_generated} tokens")
    if group is not None:
        gathered = mx.distributed.all_gather(
            mx.array([check_for_cancel_every]), group=group
        )
        # On the CPU before the GPU max (see PipelineLastLayer)
        mx.eval(gathered)
        check_for_cancel_every = int(mx.max(gathered).item())

    logger.info(
        f"runner checking for cancellation every {check_for_cancel_every} tokens"
    )

    return check_for_cancel_every


def ban_token_ids(token_ids: list[int]) -> Callable[[mx.array, mx.array], mx.array]:
    token_ids = [int(t) for t in token_ids]

    def proc(_history: mx.array, logits: mx.array) -> mx.array:
        for tid in token_ids:
            logits[..., tid] = -1e9
        return logits

    return proc


def eos_ids_from_tokenizer(tokenizer: TokenizerWrapper) -> list[int]:
    eos: list[int] | None = getattr(tokenizer, "eos_token_ids", None)
    if eos is None:
        return []
    return eos


def extract_top_logprobs(
    logprobs: mx.array,
    tokenizer: TokenizerWrapper,
    top_logprobs: int,
    selected_token: int,
    precomputed_indices: list[int] | None = None,
    precomputed_values: list[float] | None = None,
    precomputed_selected: float | None = None,
) -> tuple[float, list[TopLogprobItem]]:
    if (
        precomputed_indices is not None
        and precomputed_values is not None
        and precomputed_selected is not None
    ):
        top_indices_list: list[int] = precomputed_indices[:top_logprobs]
        top_values_list: list[float] = precomputed_values[:top_logprobs]
        selected_logprob = precomputed_selected
    else:
        selected_logprob_arr = logprobs[selected_token]
        top_logprobs = min(top_logprobs, logprobs.shape[0] - 1)
        top_indices = mx.argpartition(-logprobs, top_logprobs)[:top_logprobs]
        top_values = logprobs[top_indices]
        sort_order = mx.argsort(-top_values)
        top_indices = top_indices[sort_order]
        top_values = top_values[sort_order]
        mx.eval(selected_logprob_arr, top_indices, top_values)
        selected_logprob = float(selected_logprob_arr.item())
        top_indices_list = top_indices.tolist()  # type: ignore
        top_values_list = top_values.tolist()  # type: ignore

    # Convert to list of TopLogprobItem
    top_logprob_items: list[TopLogprobItem] = []
    for token_id, token_logprob in zip(top_indices_list, top_values_list, strict=True):
        if math.isnan(token_logprob):
            continue

        # Decode token ID to string
        token_str = tokenizer.decode([token_id])
        top_logprob_items.append(
            TopLogprobItem(
                token=token_str,
                logprob=token_logprob,
                bytes=list(token_str.encode("utf-8")),
            )
        )

    return selected_logprob, top_logprob_items


def save_to_prefix_cache(
    kv_prefix_cache: KVPrefixCache,
    matched_index: int | None,
    all_prompt_tokens: mx.array,
    caches: KVCacheType,
    cache_snapshots: list[CacheSnapshot] | None,
    prefix_hit_length: int,
    min_prefix_hit_length: int,
    media_regions: list[MediaRegion] | None = None,
    prefill_tps: float = 0.0,
    lend: bool = False,
) -> None:
    """Keep a prefilled prompt's cache: over the entry it was restored from when it
    continues that one enough, otherwise as a new entry. With ``lend`` the caller goes on
    writing in ``caches`` and ends with KVPrefixCache.take_back."""
    if matched_index is not None and continues_entry(
        prefix_hit_length, len(all_prompt_tokens), min_prefix_hit_length
    ):
        kv_prefix_cache.update_kv_cache(
            matched_index,
            all_prompt_tokens,
            caches,
            cache_snapshots,
            restore_pos=prefix_hit_length,
            media_regions=media_regions,
            prefill_tps=prefill_tps,
            lend=lend,
        )
    else:
        kv_prefix_cache.add_kv_cache(
            all_prompt_tokens,
            caches,
            cache_snapshots,
            media_regions=media_regions,
            prefill_tps=prefill_tps,
            lend=lend,
        )


def _give_back(
    kv_prefix_cache: KVPrefixCache,
    error: type[BaseException] | None,
    _value: BaseException | None,
    _traceback: TracebackType | None,
) -> None:
    """At a request's end. A cancelled one (or one whose generator was closed) stopped
    between two steps; after any other error its arrays can't be trusted."""
    kv_prefix_cache.take_back(
        intact=error is None or issubclass(error, (PrefillCancelled, GeneratorExit))
    )


def mlx_generate(
    model: Model,
    tokenizer: TokenizerWrapper,
    task: TextGenerationTaskParams,
    prompt: str,
    kv_prefix_cache: KVPrefixCache | None,
    group: mx.distributed.Group | None,
    on_prefill_progress: Callable[[int, int], None] | None = None,
    distributed_prompt_progress_callback: Callable[[], None] | None = None,
    on_generation_token: Callable[[], None] | None = None,
    vision_processor: VisionProcessor | None = None,
    context_length: int = 0,
) -> Generator[GenerationResponse]:
    """One request, alone on the model. However it ends, a prefix cache entry it borrowed is
    given back once its token stream has stopped writing."""
    with contextlib.ExitStack() as at_end:
        yield from _generate(
            model,
            tokenizer,
            task,
            prompt,
            kv_prefix_cache,
            group,
            on_prefill_progress,
            distributed_prompt_progress_callback,
            on_generation_token,
            vision_processor,
            context_length,
            at_end,
        )


def _generate(
    model: Model,
    tokenizer: TokenizerWrapper,
    task: TextGenerationTaskParams,
    prompt: str,
    kv_prefix_cache: KVPrefixCache | None,
    group: mx.distributed.Group | None,
    on_prefill_progress: Callable[[int, int], None] | None,
    distributed_prompt_progress_callback: Callable[[], None] | None,
    on_generation_token: Callable[[], None] | None,
    vision_processor: VisionProcessor | None,
    context_length: int,
    at_end: contextlib.ExitStack,
) -> Generator[GenerationResponse]:
    # Ensure that generation stats only contains peak memory for this generation
    reset_peak_memory()
    # The API gives every request a seed. A task made here (warmup) has none, and every
    # device must then take the same.
    seed = task.seed if task.seed is not None else 42
    mx.random.seed(seed)

    # Encode prompt once at the top and fix unmatched think tags
    all_prompt_tokens = encode_prompt(tokenizer, prompt)
    if not keeps_think_tags(task, model_type_of(model)):
        all_prompt_tokens = fix_unmatched_think_end_tokens(all_prompt_tokens, tokenizer)
    min_prefix_hit_length = max(
        MIN_PREFIX_HIT_TO_UPDATE, system_prompt_token_count(task, tokenizer)
    )

    vision: VisionResult | None = None
    if vision_processor is not None:
        try:
            vision = prepare_vision(
                images=task.images,
                chat_template_messages=task.chat_template_messages,
                vision_processor=vision_processor,
                tokenizer=tokenizer,
                model=model,
                model_id=task.model,
                task_params=task,
            )
        except Exception:
            logger.opt(exception=True).warning(
                "Vision processing failed, falling back to text-only"
            )
    if vision is not None:
        all_prompt_tokens = vision.prompt_tokens
    media_regions: list[MediaRegion] = vision.media_regions if vision else []
    # Before any work on a request the model can't take (and any collective)
    check_context_length(len(all_prompt_tokens), task.max_output_tokens, context_length)

    # Do not use the prefix cache if we are trying to do benchmarks.
    is_bench = task.bench
    if is_bench and not task.use_prefix_cache:
        kv_prefix_cache = None

    # Whether the prefix cache and this request can share one copy of the conversation. Not
    # with a remote prefill, which writes whole caches, nor with an attached MTP runtime,
    # whose decoder isn't covered by the tests of this.
    shares_cache = task.prefill_endpoint is None and get_runtime(model) is None
    if kv_prefix_cache is not None and shares_cache:
        at_end.push(functools.partial(_give_back, kv_prefix_cache))

    # Use prefix cache if available, otherwise create fresh cache
    prefix_hit_length = 0
    matched_index: int | None = None
    is_exact_hit = False
    if kv_prefix_cache is None:
        caches = make_kv_cache(model=model)
        prompt_tokens = all_prompt_tokens
    else:
        caches, prompt_tokens, matched_index, is_exact_hit = (
            kv_prefix_cache.get_kv_cache(
                model,
                all_prompt_tokens,
                media_regions=media_regions,
                borrow_from=min_prefix_hit_length if shares_cache else None,
            )
        )
        prefix_hit_length = len(all_prompt_tokens) - len(prompt_tokens)
        if prefix_hit_length > 0:
            logger.info(
                f"KV cache hit: {prefix_hit_length}/{len(all_prompt_tokens)} tokens cached ({100 * prefix_hit_length / len(all_prompt_tokens):.1f}%)"
            )

    # Turn-boundary checkpoints (cache.TURN_CHECKPOINTS): where this prefill stops to
    # checkpoint, and the MTP head's input kept with the snapshot it was restored from
    turn_checkpoints: list[TurnCheckpoint] | None = None
    restored_mtp_hidden: mx.array | None = None
    if kv_prefix_cache is not None:
        turn_checkpoints = plan_turn_checkpoints(
            tokenizer,
            all_prompt_tokens,
            prefix_hit_length,
            caches,
            kv_prefix_cache,
            matched_index,
        )
    if (
        turn_checkpoints is not None
        and kv_prefix_cache is not None
        and matched_index is not None
        and prefix_hit_length > 0
    ):
        restored_mtp_hidden = kv_prefix_cache.restored_mtp_hidden(
            matched_index, prefix_hit_length
        )
        restore_head = cast(
            Callable[[KVCacheType, int, mx.array], None] | None,
            getattr(model, "spec_restore_head", None),
        )
        if restored_mtp_hidden is not None and restore_head is not None:
            # qwen4_exp: the head's first pair after the restore from the kept streams
            restore_head(caches, prefix_hit_length, restored_mtp_hidden)

    logits_processors: list[Callable[[mx.array, mx.array], mx.array]] = (
        make_logits_processors(
            repetition_penalty=task.repetition_penalty,
            repetition_context_size=task.repetition_context_size
            if task.repetition_context_size is not None
            else 20,
            presence_penalty=task.presence_penalty,
            frequency_penalty=task.frequency_penalty,
        )
    )
    if is_bench:
        # Only sample length eos tokens
        eos_ids = eos_ids_from_tokenizer(tokenizer)
        logits_processors = [ban_token_ids(eos_ids)] + logits_processors
    opening = forced_tool_call(model, tokenizer, task, prompt)
    if opening is not None:
        logits_processors = [*logits_processors, opening]

    sampler = make_sampler(
        temp=task.temperature if task.temperature is not None else 0.7,
        top_p=task.top_p if task.top_p is not None else 1.0,
        min_p=task.min_p if task.min_p is not None else 0.05,
        top_k=task.top_k if task.top_k is not None else 0,
    )
    # qwen4_exp: the same words with and without guess-ahead (EXO_ROW_EXACT) take the same
    # random numbers for a token too
    place_draw = (
        draws_by_place(seed) if getattr(model, "steps_agree", False) is True else None
    )

    # Normalize stop sequences to a list
    stop_sequences: list[str] = (
        ([task.stop] if isinstance(task.stop, str) else task.stop)
        if task.stop is not None
        else []
    )
    max_stop_len = max((len(s) for s in stop_sequences), default=0)

    maybe_vision_ctx = (
        patch_embed_tokens(
            model,
            vision.embeddings,
            prefix_hit_length,
            len(prompt_tokens) - 1,
            image_token_id=vision.image_token_id,
        )
        if vision is not None
        else contextlib.nullcontext()
    )
    use_remote = (
        len(prompt_tokens) > REMOTE_PREFILL_MIN_TOKENS
        and task.prefill_endpoint is not None
    )
    remote_prefilled = False
    prefill_tps = 0.0
    prefill_tokens = 0
    ssm_snapshots_list: list[CacheSnapshot] = []
    # MTP speculative decoding: only for plain text requests the local prefill
    # handles end to end (the head is primed from the trunk's hidden states as
    # prefill produces them).
    mtp_rt = get_runtime(model)
    if mtp_rt is not None and (vision is not None or use_remote):
        mtp_rt = None
    mtp_head_cache = (
        mtp_rt.head.make_cache()
        if mtp_rt is not None and mtp_rt.head is not None
        else None
    )
    with (
        maybe_vision_ctx,
        prime_during_prefill(
            mtp_rt,
            prompt_tokens,
            mtp_head_cache,
            previous_hidden=restored_mtp_hidden,
        ) as primer,
    ):
        if use_remote and task.prefill_endpoint is not None:
            try:
                prefill_tps, prefill_tokens, ssm_snapshots_list = remote_prefill(
                    prompt_tokens[:-1],
                    caches,
                    on_prefill_progress,
                    endpoint=task.prefill_endpoint,
                    request_id=str(uuid.uuid4()),
                    model_id=str(task.model),
                    start_pos=prefix_hit_length,
                )
                remote_prefilled = True
            except Exception:
                logger.opt(exception=True).warning(
                    "Remote prefill failed, falling back to local prefill"
                )
        if not remote_prefilled:
            prefill_tps, prefill_tokens, ssm_snapshots_list = prefill(
                model,
                tokenizer,
                sampler,
                prompt_tokens[:-1],
                caches,
                group,
                on_prefill_progress,
                distributed_prompt_progress_callback,
                checkpoints=turn_checkpoints,
                mtp_hidden_at=_mtp_hidden_source(
                    model, primer, caches, prefix_hit_length, restored_mtp_hidden
                )
                if turn_checkpoints is not None
                else None,
            )
    cache_snapshots: list[CacheSnapshot] | None = ssm_snapshots_list or None

    if kv_prefix_cache is not None and matched_index is not None and is_exact_hit:
        prefill_tps = kv_prefix_cache.prefill_tps[matched_index]

    if kv_prefix_cache is not None:
        save_to_prefix_cache(
            kv_prefix_cache,
            matched_index,
            all_prompt_tokens,
            caches,
            cache_snapshots,
            prefix_hit_length,
            min_prefix_hit_length,
            media_regions=media_regions,
            prefill_tps=prefill_tps,
            lend=shares_cache,
        )

    # stream_generate starts from the last token
    last_token = prompt_tokens[-2:]

    max_tokens = task.max_output_tokens or MAX_TOKENS
    accumulated_text = ""
    generated_text_parts: list[str] = []
    reply_tokens: list[int] = []
    generation_start_time = time.perf_counter()
    usage: Usage | None = None
    logger.info("Starting decode")
    mx_barrier(group)

    if mtp_rt is not None:
        token_stream = mtp_stream_generate(
            model=model,
            tokenizer=tokenizer,
            rt=mtp_rt,
            last_tokens=last_token,
            max_tokens=max_tokens,
            sampler=sampler,
            logits_processors=logits_processors,
            cache=caches,
            head_cache=mtp_head_cache,
            prompt_tokens_total=len(all_prompt_tokens),
        )
    elif (mode := mtp_decode_mode(model, task, caches, group)) != "plain":
        # qwen4_exp: speculative decoding with the model's own MTP head (exo#2608), and
        # with EXO_MTP_OVERLAP the next step started while the last stage checks this one
        generate_speculatively = (
            mtp_overlap_stream_generate
            if mode == "overlapped"
            else qwen4_exp_mtp_stream_generate
        )
        token_stream = generate_speculatively(
            model,
            tokenizer,
            cast(list[int], last_token.tolist()),
            max_tokens,
            sampler,
            logits_processors,
            caches,
            group,
            place_draw,
        )
    else:
        token_stream = stream_generate(
            model=model,
            tokenizer=tokenizer,
            prompt=last_token,
            max_tokens=max_tokens,
            sampler=sampler if place_draw is None else in_order(sampler, place_draw),
            logits_processors=logits_processors,
            prompt_cache=caches,
            prefill_step_size=1,
            kv_group_size=KV_GROUP_SIZE,
            kv_bits=KV_BITS,
        )

    # Before the prefix cache takes its buffers back: a closed stream may still undo a step
    at_end.callback(token_stream.close)

    for completion_tokens, out in enumerate(token_stream, start=1):
        generated_text_parts.append(out.text)
        if REPLY_PROBE or KEEP_REPLY:
            reply_tokens.append(int(out.token))
        accumulated_text += out.text

        # Check for stop sequences
        text = out.text
        finish_reason: FinishReason | None = cast(
            FinishReason | None, out.finish_reason
        )
        stop_matched = False

        if stop_sequences:
            for stop_seq in stop_sequences:
                if stop_seq in accumulated_text:
                    # Trim text to just before the stop sequence
                    stop_index = accumulated_text.find(stop_seq)
                    text_before_stop = accumulated_text[:stop_index]
                    chunk_start = len(accumulated_text) - len(out.text)
                    text = text_before_stop[chunk_start:]
                    finish_reason = "stop"
                    stop_matched = True
                    break

        is_done = finish_reason is not None

        stats: GenerationStats | None = None
        if is_done:
            stats = GenerationStats(
                prompt_tps=float(prefill_tps or out.prompt_tps),
                generation_tps=float(out.generation_tps),
                prompt_tokens=int(prefill_tokens + out.prompt_tokens),
                generation_tokens=int(out.generation_tokens),
                peak_memory_usage=Memory.from_gb(
                    max(out.peak_memory, get_peak_memory() / 1e9)
                ),
            )
            if not stop_matched and out.finish_reason not in get_args(FinishReason):
                logger.warning(
                    f"Model generated unexpected finish_reason: {out.finish_reason}"
                )

            total_prompt_tokens = len(all_prompt_tokens)
            usage = Usage(
                prompt_tokens=total_prompt_tokens,
                completion_tokens=completion_tokens,
                total_tokens=total_prompt_tokens + completion_tokens,
                prompt_tokens_details=PromptTokensDetails(
                    cached_tokens=prefix_hit_length
                ),
                completion_tokens_details=CompletionTokensDetails(reasoning_tokens=0),
            )

        # Extract logprobs from the full vocabulary logprobs array
        logprob: float | None = None
        top_logprobs: list[TopLogprobItem] | None = None
        if task.logprobs:
            with mx.stream(generation_stream):
                logprob, top_logprobs = extract_top_logprobs(
                    logprobs=out.logprobs,
                    tokenizer=tokenizer,
                    top_logprobs=task.top_logprobs or DEFAULT_TOP_LOGPROBS,
                    selected_token=out.token,
                )

        if is_done:
            # Log generation stats
            generation_elapsed = time.perf_counter() - generation_start_time
            generated_tokens = len(generated_text_parts)
            generation_tps = (
                generated_tokens / generation_elapsed if generation_elapsed > 0 else 0.0
            )
            logger.debug(
                f"Generation complete: prefill {prompt_tokens} tokens @ "
                f"{prefill_tps:.1f} tok/s, generated {generated_tokens} tokens @ "
                f"{generation_tps:.1f} tok/s"
            )
        if on_generation_token is not None:
            on_generation_token()

        yield GenerationResponse(
            text=text,
            token=out.token,
            logprob=logprob,
            top_logprobs=top_logprobs,
            finish_reason=finish_reason,
            stats=stats,
            usage=usage,
        )

        if is_done:
            if kv_prefix_cache is None:
                mx_barrier(group)
                break
            kv_prefix_cache.note_reply(all_prompt_tokens, reply_tokens)
            if shares_cache:
                # It may still have a step to undo
                token_stream.close()
            # A barrier too: the ranks agree on what they keep
            kv_prefix_cache.keep_reply(
                all_prompt_tokens,
                reply_tokens,
                caches,
                _mtp_hidden_source(model, None, caches, -1, None),
            )
            break

        # Limit accumulated_text to what's needed for stop sequence detection
        if max_stop_len > 0 and len(accumulated_text) > max_stop_len:
            accumulated_text = accumulated_text[-max_stop_len:]
