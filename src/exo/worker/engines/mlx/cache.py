import copy
import gc
import os
import zlib
from collections.abc import Callable, Sequence
from copy import deepcopy
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal, cast, final

import mlx.core as mx
import numpy as np
import numpy.typing as npt
import psutil
from mlx_lm.models.cache import (
    ArraysCache,
    CacheList,
    KVCache,
    QuantizedKVCache,
    RotatingKVCache,
)
from mlx_lm.tokenizer_utils import TokenizerWrapper

from exo.shared.types.memory import Memory
from exo.worker.engines.mlx.cache_copy import copy_rotating_kv_cache, detached_copy
from exo.worker.engines.mlx.constants import CACHE_GROUP_SIZE, KV_CACHE_BITS
from exo.worker.engines.mlx.models.deepseek_v4.cache import copy_deepseek_v4_cache
from exo.worker.engines.mlx.models.deepseek_v4.model import (
    DeepseekV4Cache,
)
from exo.worker.engines.mlx.state_codec import (
    EncodedArraysCache,
    encode_arrays_cache,
)
from exo.worker.engines.mlx.types import KVCacheType, Model, SnapshotCache
from exo.worker.runner.bootstrap import logger

if TYPE_CHECKING:
    from exo.worker.engines.mlx.vision import MediaRegion


# Fraction of device memory above which LRU eviction kicks in: when less than
# 4GB is left. A large model sharded over a cluster leaves each node above a
# fixed fraction such as 80% at all times (DeepSeek V4 Flash on 4x 64GB uses
# ~87% with nothing cached), so every entry was evicted as soon as it was
# stored and two agent sessions re-prefilled their whole context on every turn.
# _MAX_BYTES bounds what the entries themselves hold.
def _default_memory_threshold() -> float:
    total = Memory.from_bytes(psutil.virtual_memory().total)
    return min(0.94, 1 - Memory.from_gb(4).in_bytes / total.in_bytes)


_MEMORY_THRESHOLD = float(
    os.environ.get("EXO_MEMORY_THRESHOLD", _default_memory_threshold())
)

# Limits on the prefix cache besides memory pressure. Every request adds an entry (its whole
# KV and state cache: about 150 MB for a 27B hybrid model), and memory pressure only starts
# evicting at 70-85% of RAM: a node that had cached ~300 entries in half an hour generated at
# a third of its starting speed.
_MAX_ENTRIES = int(os.environ.get("EXO_PREFIX_CACHE_MAX_ENTRIES", "64"))
_MAX_BYTES = int(
    os.environ.get(
        "EXO_PREFIX_CACHE_MAX_BYTES", str(psutil.virtual_memory().total // 10)
    )
)


# A prompt updates the entry it was restored from, instead of getting one of its own, when
# at least this share of it came from there
_MIN_PREFIX_HIT_RATIO_TO_UPDATE = 0.5

# A follow-up borrows its entry's buffers (KVPrefixCache.get_kv_cache) only if that cuts at
# most this many tokens off the entry's prompt: what a prompt that goes back to the entry
# reads again if the follow-up is cancelled before it is saved
_MOST_TOKENS_CUT_BY_A_LOAN = 4096


# Turn-boundary checkpoints, for hybrid models whose chat template marks turns with
# <|im_start|> (Qwen3.6, Qwen4). Prefill also stops at the end of the system prompt (the
# root, which new chats of the same client share) and at the last <|im_start|> (where the
# conversation so far ends: a next turn whose template rewrote this turn's header or
# thinking diverges there) and checkpoints the recurrent state, instead of only at chunk
# ends. The positions come from the token ids, so every pipeline rank stops at the same
# ones. An entry keeps the root (pinned), the newest prompt tail, the newest
# TURN_CHECKPOINT_KEEP turn boundaries and TURN_CHECKPOINT_CHUNKS chunk ends.
# EXO_TURN_CHECKPOINTS=0 turns all of it off. It decides where every pipeline rank cuts its
# prefill chunks, so it must be set identically on every node of an instance.
TURN_CHECKPOINTS = os.environ.get("EXO_TURN_CHECKPOINTS", "1").strip().lower() not in (
    "0",
    "false",
    "off",
    "",
)
TURN_CHECKPOINT_KEEP = 8
TURN_CHECKPOINT_CHUNKS = 4
# A shorter system prompt is cheaper to prefill again than an extra stop costs
TURN_CHECKPOINT_ROOT_MIN = 512

# Where a snapshot was taken: at a prefill chunk end, at a turn boundary (the last
# <|im_start|> of a prompt), at the end of a prompt (what prefill leaves in the cache), at
# the end of the system prompt (pinned), or at the end of the reply (KEEP_REPLY)
SnapshotKind = Literal["chunk", "turn", "tail", "root", "reply"]
_KIND_PRIORITY: dict[SnapshotKind, int] = {
    "chunk": 0,
    "reply": 1,
    "tail": 2,
    "turn": 3,
    "root": 4,
}

# Whether an entry also covers the reply written after its prompt (KVPrefixCache.keep_reply),
# so that a follow-up that sends it back unchanged reads only what is new. The ranks agree on
# it after every reply: it is off if it is off on any of them.
KEEP_REPLY = os.environ.get("EXO_KEEP_REPLY", "0").strip().lower() not in (
    "0",
    "false",
    "off",
    "",
)

# Int8 recurrent-state snapshots (state_codec.py): EXO_SNAPSHOT_INT8=1 stores the GDN
# recurrent state of the prefix cache's snapshots as int8 codes with a bfloat16 scale per 32
# values of a row (about a quarter of the bytes; the conv state and the MTP head's input
# stay exact) and decodes it on restore, which is then not bit-exact. Chunk-end snapshots
# are also kept only every SNAPSHOT_SPACING tokens (turn boundaries, the root and the prompt
# tail as before), and an entry keeps INT8_RETENTION_SCALE times as many turn boundaries and
# chunk ends. Off (exact, as before) by default. It decides which snapshots exist, so where a
# rank restores a prompt: set it identically on every node of an instance.
SNAPSHOT_INT8 = os.environ.get("EXO_SNAPSHOT_INT8", "0").strip().lower() in (
    "1",
    "true",
    "on",
)
SNAPSHOT_SPACING = 4096
INT8_RETENTION_SCALE = 3

# The reply probe (KVPrefixCache.note_reply): keeps each entry's decoded reply tokens and
# logs, for a prompt that continues the entry, how many of them it repeats. Measurement
# only; EXO_REPLY_PROBE=0 turns it off (nothing collected, stored or logged).
REPLY_PROBE = os.environ.get("EXO_REPLY_PROBE", "1").strip().lower() not in (
    "0",
    "false",
    "off",
    "",
)


def snapshot_limits() -> tuple[int, int]:
    """(turn boundaries, chunk ends) an entry keeps besides its root and tail."""
    scale = INT8_RETENTION_SCALE if SNAPSHOT_INT8 else 1
    return TURN_CHECKPOINT_KEEP * scale, TURN_CHECKPOINT_CHUNKS * scale


SnapshotState = (
    RotatingKVCache
    | ArraysCache
    | EncodedArraysCache
    | CacheList
    | DeepseekV4Cache
    | SnapshotCache
)


class CacheSnapshot:
    """Snapshot of states at a known token position."""

    def __init__(
        self,
        states: list[SnapshotState | None],
        token_count: int,
        kind: SnapshotKind = "chunk",
        mtp_hidden: mx.array | None = None,
    ):
        self.states = states
        self.token_count = token_count
        self.kind: SnapshotKind = kind
        # On the stage with an MTP head: the head's input at position token_count - 1
        # (model specific), so that after a restore here its first pair is exact
        self.mtp_hidden = mtp_hidden


@dataclass(frozen=True)
class TurnCheckpoint:
    """Prefill stops after ``position`` tokens and snapshots the state there."""

    position: int
    kind: SnapshotKind


def turn_boundary_checkpoints(
    tokens: Sequence[int] | npt.NDArray[np.int64],
    start: int,
    end: int,
    turn_token: int,
    root_min_tokens: int,
    system_token: int | None = None,
) -> list[TurnCheckpoint]:
    """Where a prefill of ``tokens[start:end]`` stops to checkpoint, sorted, every
    position strictly between start and end:

    - the root: the end of the system prompt (with the tools), i.e. the first
      ``turn_token`` after position 0 that does not open another system message
      (``system_token`` right after it; Qwen4's template renders the reasoning effort
      and the tools as a system message of their own, before the client's), when it
      is root_min_tokens or more;
    - the last ``turn_token``: the start of the newest turn's header.

    A pure function of the token ids, so every pipeline rank computes the same."""
    ids: npt.NDArray[np.int64] = np.asarray(tokens, dtype=np.int64)
    is_turn: npt.NDArray[np.bool_] = np.equal(ids, turn_token)
    found: npt.NDArray[np.intp] = np.flatnonzero(is_turn)
    at = cast(list[int], found.tolist())
    checkpoints: list[TurnCheckpoint] = []
    root = next(
        (
            i
            for i in at
            if i >= 1
            and (
                system_token is None or i + 1 >= len(ids) or ids[i + 1] != system_token
            )
        ),
        None,
    )
    if root is not None and start < root < end and root >= root_min_tokens:
        checkpoints.append(TurnCheckpoint(root, "root"))
    last = next((i for i in reversed(at) if start < i < end), None)
    if last is not None and all(c.position != last for c in checkpoints):
        checkpoints.append(TurnCheckpoint(last, "turn"))
    return sorted(checkpoints, key=lambda c: c.position)


def chunk_sizes(total: int, step: int, stops: Sequence[int] = ()) -> list[int]:
    """Prefill chunks over ``total`` tokens: at most ``step`` each, and every stop
    (0 < stop < total) ends one. The chunks after a stop start a new run of ``step``."""
    sizes: list[int] = []
    done = 0
    for boundary in [*sorted({s for s in stops if 0 < s < total}), total]:
        while done < boundary:
            size = min(step, boundary - done)
            sizes.append(size)
            done += size
    return sizes


def retain_snapshots(
    snapshots: list[CacheSnapshot],
    keep_turns: int | None = None,
    keep_chunks: int | None = None,
) -> list[CacheSnapshot]:
    """The snapshots an entry keeps. Untagged lists (every snapshot of a prompt a chunk end:
    turn checkpoints off, or a model they don't apply to) are kept whole, but for older
    replies' ends. Otherwise: one snapshot per position (the higher kind), none at position 0
    (an empty state), the newest root (pinned), the newest tail, the newest reply's end, and
    the newest keep_turns turn boundaries and keep_chunks chunk ends (snapshot_limits() by
    default)."""
    if all(s.kind == "chunk" for s in snapshots):
        return snapshots
    if all(s.kind in ("chunk", "reply") for s in snapshots):
        newest = max((s.token_count for s in snapshots if s.kind == "reply"), default=0)
        return [s for s in snapshots if s.kind == "chunk" or s.token_count == newest]
    default_turns, default_chunks = snapshot_limits()
    keep_turns = default_turns if keep_turns is None else keep_turns
    keep_chunks = default_chunks if keep_chunks is None else keep_chunks
    by_position: dict[int, CacheSnapshot] = {}
    for snapshot in snapshots:
        if snapshot.token_count <= 0:
            continue
        kept = by_position.get(snapshot.token_count)
        if kept is None or _KIND_PRIORITY[snapshot.kind] > _KIND_PRIORITY[kept.kind]:
            by_position[snapshot.token_count] = snapshot
    newest_first = sorted(by_position.values(), key=lambda s: -s.token_count)
    limits: dict[SnapshotKind, int] = {
        "root": 1,
        "tail": 1,
        "reply": 1,
        "turn": keep_turns,
        "chunk": keep_chunks,
    }
    counts: dict[SnapshotKind, int] = dict.fromkeys(limits, 0)
    retained: list[CacheSnapshot] = []
    for snapshot in newest_first:
        if counts[snapshot.kind] < limits[snapshot.kind]:
            counts[snapshot.kind] += 1
            retained.append(snapshot)
    return sorted(retained, key=lambda s: s.token_count)


def encode_snapshot(snapshot: CacheSnapshot) -> None:
    """Store the recurrent state of ``snapshot``'s ArraysCache states as int8
    (state_codec); the other states as they are. Repeating it changes nothing."""
    snapshot.states = [
        encode_arrays_cache(state) if isinstance(state, ArraysCache) else state
        for state in snapshot.states
    ]


def settle_prefill_snapshots(snapshots: list[CacheSnapshot], tagged: bool) -> None:
    """Called by prefill each time it appends a snapshot, so that the snapshots it holds
    until the prompt is read stay few and small. The newest two stay as they are (the
    second newest may become the prompt tail that prefill restores the cache from, the
    newest is dropped). The one before them is settled: with EXO_SNAPSHOT_INT8, a chunk
    end less than SNAPSHOT_SPACING tokens after the snapshot before it is dropped and any
    other is encoded. Of tagged lists (turn-boundary checkpoints), only the newest chunk
    ends the entry will keep are held (never the first snapshot, at the prompt's start):
    retain_snapshots would drop the others anyway."""
    settled = len(snapshots) - 3
    if settled < 0:
        return
    snapshot = snapshots[settled]
    if SNAPSHOT_INT8:
        if (
            snapshot.kind == "chunk"
            and settled > 0
            and snapshot.token_count - snapshots[settled - 1].token_count
            < SNAPSHOT_SPACING
        ):
            del snapshots[settled]
        else:
            encode_snapshot(snapshot)
    if not tagged:
        return
    _, keep_chunks = snapshot_limits()
    chunk_ends = [
        i
        for i, s in enumerate(snapshots[: len(snapshots) - 2])
        if i > 0 and s.kind == "chunk"
    ]
    for i in reversed(chunk_ends[: max(0, len(chunk_ends) - keep_chunks)]):
        del snapshots[i]


def _stored(snapshots: list[CacheSnapshot]) -> list[CacheSnapshot]:
    """``snapshots`` as an entry stores them: encoded with EXO_SNAPSHOT_INT8."""
    if SNAPSHOT_INT8:
        for snapshot in snapshots:
            encode_snapshot(snapshot)
    return snapshots


def _copy_arrays_cache(ac: ArraysCache) -> ArraysCache:
    entries: list[mx.array | None] = []
    for entry in ac.cache:
        if entry is None:
            entries.append(None)
            continue
        assert isinstance(entry, mx.array)
        entries.append(detached_copy(entry))
    copy = ArraysCache(len(entries))
    copy.cache = entries
    return copy


def _copy_cache_list(cl: CacheList) -> CacheList:
    inners: list[object] = list(cl)  # type: ignore[reportUnknownArgumentType]
    copied: list[object] = []
    for inner in inners:
        if isinstance(inner, RotatingKVCache):
            snap = copy_rotating_kv_cache(inner)
            copied.append(snap if snap is not None else deepcopy(inner))
        elif isinstance(inner, ArraysCache):
            copied.append(_copy_arrays_cache(inner))
        else:
            copied.append(deepcopy(inner))
    return CacheList(*copied)


def copy_snapshot_entry(
    entry: SnapshotState | None,
) -> ArraysCache | RotatingKVCache | CacheList | DeepseekV4Cache | SnapshotCache | None:
    """A live cache entry restored from a snapshot state (int8 states decoded)."""
    match entry:
        case None:
            return None
        case RotatingKVCache():
            snap = copy_rotating_kv_cache(entry)
            return snap if snap is not None else deepcopy(entry)
        case ArraysCache():
            return _copy_arrays_cache(entry)
        case EncodedArraysCache():
            return entry.decode()
        case CacheList():
            return _copy_cache_list(entry)
        case DeepseekV4Cache():
            return copy_deepseek_v4_cache(entry)
        case SnapshotCache():
            return entry.prefix_cache_snapshot()


def snapshot_ssm_states(cache: KVCacheType) -> CacheSnapshot:
    states: list[SnapshotState | None] = []
    for c in cache:
        if isinstance(c, ArraysCache):
            states.append(_copy_arrays_cache(c))
        elif isinstance(c, RotatingKVCache):
            states.append(copy_rotating_kv_cache(c))
        elif isinstance(c, CacheList) and not bool(c.is_trimmable()):  # type: ignore[reportUnknownMemberType]
            states.append(_copy_cache_list(c))
        elif isinstance(c, DeepseekV4Cache):
            states.append(copy_deepseek_v4_cache(c))
        elif isinstance(c, SnapshotCache):
            states.append(c.prefix_cache_snapshot())
        else:
            states.append(None)
    token_count = cache_length(cache)
    return CacheSnapshot(states=states, token_count=token_count)


def _find_nearest_snapshot(
    snapshots: list[CacheSnapshot],
    target_token_count: int,
) -> CacheSnapshot | None:
    best: CacheSnapshot | None = None
    for snap in snapshots:
        if snap.token_count <= target_token_count and (
            best is None or snap.token_count > best.token_count
        ):
            best = snap
    return best


def is_non_trimmable_cache_entry(c: object) -> bool:
    """A cache entry is non-trimmable if `trim(n)` can't roll back its full
    state — meaning the prefill +2 rollback must snapshot+restore it instead.
    """
    if isinstance(c, (ArraysCache, RotatingKVCache)):
        return True
    if isinstance(c, CacheList):
        return not bool(c.is_trimmable())  # type: ignore[reportUnknownMemberType]
    return isinstance(c, (DeepseekV4Cache, SnapshotCache))


def has_non_kv_caches(cache: KVCacheType) -> bool:
    """Check if a cache contains any ArraysCache (SSM) entries."""
    return any(is_non_trimmable_cache_entry(c) for c in cache)


def continues_entry(hit_length: int, prompt_length: int, min_hit_length: int) -> bool:
    """Whether a prompt with ``hit_length`` tokens restored from an entry is saved over that
    entry; otherwise it gets one of its own."""
    return (
        hit_length >= min_hit_length
        and hit_length >= _MIN_PREFIX_HIT_RATIO_TO_UPDATE * prompt_length
    )


def _can_lend(cache: KVCacheType) -> bool:
    """Whether an entry can share its buffers with the request that writes on in them: its
    attention caches only append after their length, so the entry's rows stay as they are.
    Recurrent states are replaced at every step and small: the entry has its own. Any other
    kind of cache is copied whole."""
    return any(isinstance(c, KVCache) for c in cache) and all(
        isinstance(c, (KVCache, ArraysCache)) for c in cache
    )


def _moved(cache: KVCache, length: int) -> KVCache:
    """``cache`` cut to ``length`` tokens as a new object. The old one is left empty: what
    still refers to it (the MTP head's tracker, a generator closed late) neither reaches the
    buffers nor keeps them alive."""
    moved = copy.copy(cache)
    moved.offset = length
    fields = cast(dict[str, object], vars(cache))
    for name, value in list(fields.items()):
        if isinstance(value, mx.array):
            setattr(cache, name, None)
    cache.offset = 0
    return moved


@final
@dataclass(frozen=True)
class _Loan:
    """An entry whose KV caches are the very objects a running request writes on in."""

    caches: list[object]  # the entry's list in KVPrefixCache.caches
    lengths: list[int | None]  # each KV cache's length in the entry


class KVPrefixCache:
    """The caches of earlier prompts.

    A copied KV cache shares its buffers only until either side writes, and then exists
    twice: 1.9 GB more on one node for a Qwen4 35B at 128K. A request that runs alone
    therefore borrows (``get_kv_cache(borrow_from=...)``, ``lend=True`` when it is saved):
    the entry and the request hold the same KV caches, the entry with its own length, which
    the request only writes after. At every moment the entry is a valid one of the tokens in
    its prompt, whatever becomes of the request, and ``take_back`` ends the loan. Before
    that, ``keep_reply`` makes the entry one of the prompt and the finished reply."""

    def __init__(self, group: mx.distributed.Group | None):
        # The tokens (ints) each entry's caches cover, plus a prompt's last two
        self.prompts: list[mx.array] = []
        # How many of them are the prompt's: the rest is the reply (keep_reply)
        self._prompt_lengths: list[int] = []
        self.caches: list[KVCacheType] = []
        self._snapshots: list[list[CacheSnapshot] | None] = []
        self._media_regions: list[list["MediaRegion"]] = []
        self._last_used: list[int] = []  # monotonic counter of last access per entry
        self._entry_bytes: list[int] = []
        self.prefill_tps: list[float] = []
        # The tokens decoded after each entry's prompt, for the reply probe (note_reply)
        self._replies: list[list[int] | None] = []
        self._access_counter: int = 0
        self._group = group
        self._loan: _Loan | None = None

    def clear(self):
        """Clear all cached prompts and caches."""
        self.prompts.clear()
        self._prompt_lengths.clear()
        self.caches.clear()
        self._snapshots.clear()
        self._media_regions.clear()
        self._last_used.clear()
        self._entry_bytes.clear()
        self.prefill_tps.clear()
        self._replies.clear()
        self._loan = None

    def _remove(self, index: int) -> None:
        self.prompts.pop(index)
        self._prompt_lengths.pop(index)
        self.caches.pop(index)
        self._snapshots.pop(index)
        self._media_regions.pop(index)
        self._last_used.pop(index)
        self._entry_bytes.pop(index)
        self.prefill_tps.pop(index)
        self._replies.pop(index)

    def _stored_caches(self, cache: KVCacheType, lend: bool) -> KVCacheType:
        """``cache`` as an entry holds it: a copy, or lent to the request that goes on in
        it (one request at a time)."""
        if not lend or self._loan is not None or not _can_lend(cache):
            return deepcopy(cache)
        entry = [c if isinstance(c, KVCache) else deepcopy(c) for c in cache]
        self._loan = _Loan(
            caches=cast(list[object], entry),
            lengths=[c.offset if isinstance(c, KVCache) else None for c in entry],
        )
        return entry

    def take_back(self, intact: bool = True) -> None:
        """The request that borrowed an entry's buffers has ended, however it did, and no
        longer writes: cut them back to the entry's length. An entry whose request failed
        (not ``intact``) is dropped, as its arrays may depend on what failed. Nothing to do
        without a loan, or if the entry was evicted or replaced meanwhile."""
        index = self._lent_entry()
        loan, self._loan = self._loan, None
        if loan is None or index is None:
            return
        if not intact:
            self._remove(index)
            logger.info("KV cache entry dropped: the request that used it failed")
            return
        for i, length in enumerate(loan.lengths):
            if length is not None:
                loan.caches[i] = _moved(cast(KVCache, loan.caches[i]), length)
        # The last step's arrays can be lazy, and would keep what they come from alive. All
        # of a cache's: ``state`` leaves out the indexer's keys that Qwen4's has.
        mx.eval([vars(c) for c in self.caches[index]])
        # The buffers may have grown for the reply
        self._entry_bytes[index] = _entry_nbytes(
            self.caches[index], self._snapshots[index]
        )

    def _lent_entry(self) -> int | None:
        """The entry on loan, unless it was evicted or replaced meanwhile."""
        loan = self._loan
        return next(
            (i for i, c in enumerate(self.caches) if loan and c is loan.caches), None
        )

    def keep_reply(
        self,
        prompt_tokens: mx.array,
        reply_tokens: Sequence[int],
        cache: KVCacheType,
        mtp_hidden_at: Callable[[int], mx.array | None] | None = None,
    ) -> None:
        """The request that borrowed ``prompt_tokens``'s entry has finished its reply, and
        its token stream is closed: the entry now also covers the reply, as far as it was
        read into ``cache`` (its last token may not have been). The snapshot at the end of
        the prompt stays, for a next prompt that doesn't repeat the reply exactly. Nothing
        changes if the caches hold tokens nobody saw (the reply ended inside a speculative
        step), or if a rank can't or its reply differs. Every rank calls this after every
        reply. ``mtp_hidden_at`` as for prefill."""
        length = self._answered_length(prompt_tokens, reply_tokens, cache)
        if not self._ranks_agree(length, reply_tokens) or length is None:
            if KEEP_REPLY:
                logger.info("KV cache entry ends with the prompt: reply not kept")
            return
        index, loan = self._lent_entry(), self._loan
        assert index is not None and loan is not None
        if has_non_kv_caches(cache):
            end = snapshot_ssm_states(cache)
            end.kind = "reply"
            hidden = None if mtp_hidden_at is None else mtp_hidden_at(length)
            if hidden is not None:
                end.mtp_hidden = detached_copy(hidden)
            for i, state in enumerate(end.states):
                if isinstance(state, ArraysCache):
                    # The same arrays, in a list of its own: a request writes into that
                    own = ArraysCache(len(state.cache))
                    own.cache = list(state.cache)
                    loan.caches[i] = own
            snapshots = [*(self._snapshots[index] or []), end]
            self._snapshots[index] = _stored(retain_snapshots(snapshots))
        self._loan = _Loan(
            caches=loan.caches,
            lengths=[c.offset if isinstance(c, KVCache) else None for c in cache],
        )
        written = length - len(prompt_tokens)
        self.prompts[index] = mx.concatenate(
            [
                prompt_tokens,
                mx.array(list(reply_tokens[:written]), dtype=prompt_tokens.dtype),
            ]
        )
        mx.eval(self.prompts[index])
        logger.info(
            f"KV cache entry keeps {written}/{len(reply_tokens)} reply tokens: "
            f"{length} tokens"
        )

    def _answered_length(
        self, prompt_tokens: mx.array, reply_tokens: Sequence[int], cache: KVCacheType
    ) -> int | None:
        """The tokens in ``cache``, if keep_reply can keep them on this rank."""
        index, loan = self._lent_entry(), self._loan
        if not KEEP_REPLY or index is None or loan is None:
            return None
        if self.prompts[index] is not prompt_tokens or any(
            isinstance(mine, KVCache) and mine is not lent
            for mine, lent in zip(cache, loan.caches, strict=True)
        ):
            return None
        length, read = cache_length(cache), len(prompt_tokens)
        return length if read <= length <= read + len(reply_tokens) else None

    def _ranks_agree(self, length: int | None, reply_tokens: Sequence[int]) -> bool:
        if self._group is None:
            return True
        reply = np.asarray(reply_tokens, dtype=np.int32).tobytes()
        mine = [-1 if length is None else length, zlib.crc32(reply) & 0x7FFFFFFF]
        gathered = mx.distributed.all_gather(
            mx.array([mine], dtype=mx.int32),
            group=self._group,
            stream=mx.default_stream(mx.Device(mx.cpu)),
        )
        mx.eval(gathered)
        return all(
            theirs == mine for theirs in cast(list[list[int]], gathered.tolist())
        )

    def add_kv_cache(
        self,
        prompt_tokens: mx.array,
        cache: KVCacheType,
        ssm_snapshots: list[CacheSnapshot] | None = None,
        media_regions: list["MediaRegion"] | None = None,
        prefill_tps: float = 0.0,
        lend: bool = False,
    ):
        """Add a new cache entry. Evicts LRU entries if memory is high or the cache is full.
        With ``lend`` the caller goes on writing in ``cache`` and ends with take_back."""
        if ssm_snapshots:
            ssm_snapshots = _stored(retain_snapshots(ssm_snapshots)) or None
        entry_bytes = _entry_nbytes(cache, ssm_snapshots)
        self._evict_if_needed(entry_bytes)
        self.prompts.append(prompt_tokens)
        self._prompt_lengths.append(len(prompt_tokens))
        self.caches.append(self._stored_caches(cache, lend))
        self._snapshots.append(ssm_snapshots)
        self._media_regions.append(media_regions or [])
        self.prefill_tps.append(prefill_tps)
        self._replies.append(None)
        self._access_counter += 1
        self._last_used.append(self._access_counter)
        self._entry_bytes.append(entry_bytes)
        logger.info(f"KV cache added: {len(prompt_tokens)} tokens")

    def update_kv_cache(
        self,
        index: int,
        prompt_tokens: mx.array,
        cache: KVCacheType,
        snapshots: list[CacheSnapshot] | None,
        restore_pos: int,
        media_regions: list["MediaRegion"] | None = None,
        prefill_tps: float = 0.0,
        lend: bool = False,
    ):
        """Update an existing cache entry in-place. A prompt restored at the entry's
        pinned root is a new conversation sharing only the system prompt: it gets an
        entry of its own (with the root) instead of replacing that one. ``lend`` as in
        add_kv_cache."""
        old_snapshots = self._snapshots[index]
        if self.is_root_restore(index, restore_pos):
            if not any(s.kind == "root" for s in snapshots or []):
                snapshots = [
                    s
                    for s in old_snapshots or []
                    if s.kind == "root" and s.token_count == restore_pos
                ] + (snapshots or [])
            self.add_kv_cache(
                prompt_tokens, cache, snapshots, media_regions, prefill_tps, lend
            )
            return
        if self._loan is not None and self._loan.caches is self.caches[index]:
            self._loan = None  # borrowed until now, and replaced here
        merged: list[CacheSnapshot] = []
        if old_snapshots:
            merged = [s for s in old_snapshots if s.token_count <= restore_pos]
        if snapshots:
            merged.extend(snapshots)
        merged = _stored(retain_snapshots(merged))

        self.prompts[index] = prompt_tokens
        self._prompt_lengths[index] = len(prompt_tokens)
        self.caches[index] = self._stored_caches(cache, lend)
        self._snapshots[index] = merged or None
        self._media_regions[index] = media_regions or []
        self.prefill_tps[index] = prefill_tps
        self._replies[index] = None
        self._access_counter += 1
        self._last_used[index] = self._access_counter
        self._entry_bytes[index] = _entry_nbytes(cache, self._snapshots[index])
        logger.info(f"KV cache updated (index {index}): {len(prompt_tokens)} tokens")
        # An update can grow an entry past the limits too.
        self._evict_if_needed(incoming_entries=0)

    def is_root_restore(self, entry_index: int | None, restore_pos: int) -> bool:
        """Whether a restore of entry ``entry_index`` to ``restore_pos`` came from its
        pinned root checkpoint (False without an entry)."""
        return entry_index is not None and any(
            s.kind == "root" and s.token_count == restore_pos
            for s in self._snapshots[entry_index] or []
        )

    def restored_mtp_hidden(
        self, entry_index: int, restore_pos: int
    ) -> mx.array | None:
        """The MTP head's input kept with the snapshot entry ``entry_index`` was restored
        from at ``restore_pos``, if any."""
        return next(
            (
                s.mtp_hidden
                for s in self._snapshots[entry_index] or []
                if s.token_count == restore_pos
            ),
            None,
        )

    def note_reply(self, prompt_tokens: mx.array, reply_tokens: Sequence[int]) -> None:
        """Keep the tokens decoded after ``prompt_tokens`` (the very array an entry was
        stored with; nothing if it has gone) for the reply probe: a next prompt that
        continues the entry logs how many of them it repeats, which is what keep_reply saves
        re-reading. Measurement only; nothing with EXO_REPLY_PROBE=0."""
        if not REPLY_PROBE:
            return
        index = next(
            (i for i, prompt in enumerate(self.prompts) if prompt is prompt_tokens),
            None,
        )
        if index is not None:
            self._replies[index] = list(reply_tokens)

    def reply_probe(
        self, entry_index: int, prompt_tokens: mx.array, match_length: int
    ) -> int | None:
        """How many tokens of entry ``entry_index``'s reply ``prompt_tokens``, which
        matched ``match_length`` tokens of its prompt, repeats after that prompt: none when
        it diverged inside the prompt (e.g. at a stripped <think>). None without a reply."""
        reply = self._replies[entry_index]
        cached_length = self._prompt_lengths[entry_index]
        if not reply:
            return None
        if match_length < cached_length or len(prompt_tokens) <= cached_length:
            return 0
        return get_prefix_length(prompt_tokens[cached_length:], mx.array(reply))

    def _get_snapshot(
        self, entry_index: int, target_token_count: int
    ) -> tuple[int, CacheSnapshot | None]:
        if not has_non_kv_caches(self.caches[entry_index]):
            return target_token_count, None

        snapshots = self._snapshots[entry_index]
        if not snapshots:
            return 0, None

        snap = _find_nearest_snapshot(snapshots, target_token_count)
        if snap is not None:
            return snap.token_count, snap

        return 0, None

    def get_kv_cache(
        self,
        model: Model,
        prompt_tokens: mx.array,
        media_regions: list["MediaRegion"] | None = None,
        borrow_from: int | None = None,
    ) -> tuple[KVCacheType, mx.array, int | None, bool]:
        """Get KV cache for prompt, returning remaining tokens to prefill.

        Returns:
            Tuple of (cache, remaining_tokens, matched_index, is_exact) where:
            - cache: KV cache to use for generation
            - remaining_tokens: tokens that still need prefilling
            - matched_index: index of the matched entry (None if no match)
            - is_exact: True if the full prompt matched the cached entry

        For models with SSM layers (which are ArraysCache in mlx), the cache is trimmed to the
        nearest SSM snapshot position at or before the match point for correctness.
        Same for rotating KV Cache.

        Media region validation: if the token-level prefix match extends into
        a cached media region whose content_hash differs from the query's, the
        match is truncated to the start of that region.

        With ``borrow_from``, the fewest restored tokens the caller updates an entry from
        (continues_entry), a prompt that will update its entry gets that entry's own KV
        caches instead of a copy, and the entry is cut to what was restored. The caller
        ends with take_back.
        """
        max_length = len(prompt_tokens)
        query_regions = media_regions or []

        best_index: int | None = None
        best_length = 0
        is_exact = False

        # Find best cache match
        for i, cached_prompt in enumerate(self.prompts):
            length = get_prefix_length(prompt_tokens, cached_prompt)
            if length > 0:
                length = self._validate_media_match(
                    length,
                    self._media_regions[i],
                    query_regions,
                )
            if length >= max_length - 1:
                best_index, best_length = i, length
                is_exact = True
                break
            if length > best_length:
                best_index, best_length = i, length

        if best_index is None:
            return make_kv_cache(model), prompt_tokens, None, False

        # For exact match: trim to max_length-1 so remaining has the last token
        # For partial match: trim to best_length, remaining has suffix to prefill
        # This ensures stream_generate always has at least one token to start with
        has_ssm = has_non_kv_caches(self.caches[best_index])
        cached_length = cache_length(self.caches[best_index])
        if has_ssm:
            # Decoding starts with the prompt's last two tokens. An entry that covers a reply
            # has a snapshot where the same prompt without a reply would end.
            target = min(best_length, max(max_length - 2, 0))
        else:
            desired = (max_length - 1) if is_exact else best_length
            target = min(cached_length, desired)
        restore_pos, restore_snap = self._get_snapshot(best_index, target)

        # No usable snapshot — need fresh cache
        if restore_snap is None and has_ssm:
            return make_kv_cache(model), prompt_tokens, None, False

        borrows = (
            borrow_from is not None
            and self._loan is None
            and _can_lend(self.caches[best_index])
            and continues_entry(restore_pos, max_length, borrow_from)
            and not self.is_root_restore(best_index, restore_pos)
            and self._prompt_lengths[best_index] - restore_pos
            <= _MOST_TOKENS_CUT_BY_A_LOAN
        )
        prompt_cache = (
            list(self.caches[best_index])
            if borrows
            else deepcopy(self.caches[best_index])
        )
        tokens_to_trim = cached_length - restore_pos
        if tokens_to_trim > 0:
            trim_cache(prompt_cache, tokens_to_trim, restore_snap)
            # Reset cache offset to match trimmed length
            for c in prompt_cache:
                if isinstance(c, (ArraysCache, RotatingKVCache)):
                    continue
                if isinstance(c, (DeepseekV4Cache, SnapshotCache)):
                    continue
                if hasattr(c, "offset"):
                    c.offset = restore_pos

        # Refresh recency only when this prompt continues the entry (the same
        # conversation's next turn, or a re-ask). A hit that shares just a common
        # prefix such as a system prompt is followed by a new entry of its own;
        # refreshing here kept a stale entry most-recently-used, so concurrent
        # sessions evicted each other instead of it. Prefill leaves out the last
        # two prompt tokens, so a continuation hits two tokens short of the end.
        cached_prompt_length = self._prompt_lengths[best_index]
        if best_length >= cached_prompt_length - 2:
            self._access_counter += 1
            self._last_used[best_index] = self._access_counter
            repeated = self.reply_probe(best_index, prompt_tokens, best_length)
            if repeated is not None:
                logger.info(
                    f"Reply probe: the prompt repeats {repeated}/"
                    f"{len(self._replies[best_index] or [])} tokens of the cached reply "
                    f"(matched {min(best_length, cached_prompt_length)}/"
                    f"{cached_prompt_length} cached prompt tokens)"
                )
        remaining = prompt_tokens[restore_pos:]
        if borrows:
            self._cut_and_lend(best_index, restore_pos, prompt_cache)

        return prompt_cache, remaining, best_index, is_exact

    def _cut_and_lend(self, index: int, length: int, cache: KVCacheType) -> None:
        """Make entry ``index`` one of its first ``length`` tokens, which ``cache`` holds,
        and lend it to the request that goes on in ``cache``."""
        self.prompts[index] = self.prompts[index][:length]
        self._prompt_lengths[index] = length
        self.caches[index] = self._stored_caches(cache, lend=True)
        self._snapshots[index] = [
            s for s in self._snapshots[index] or [] if s.token_count <= length
        ] or None
        self._media_regions[index] = [
            r for r in self._media_regions[index] if r.start_pos < length
        ]
        self._replies[index] = None
        self._entry_bytes[index] = _entry_nbytes(cache, self._snapshots[index])

    @staticmethod
    def _validate_media_match(
        match_length: int,
        cached_regions: list["MediaRegion"],
        query_regions: list["MediaRegion"],
    ) -> int:
        if not cached_regions:
            return match_length

        query_by_start: dict[int, "MediaRegion"] = {
            r.start_pos: r for r in query_regions
        }

        for cached_r in cached_regions:
            if cached_r.start_pos >= match_length:
                break
            query_r = query_by_start.get(cached_r.start_pos)
            if query_r is None:
                continue
            if query_r.content_hash != cached_r.content_hash:
                logger.info(
                    f"Media region mismatch at pos {cached_r.start_pos}: "
                    f"cached={cached_r.content_hash[:12]}... "
                    f"query={query_r.content_hash[:12]}... — "
                    f"truncating match from {match_length} to {cached_r.start_pos}"
                )
                match_length = cached_r.start_pos
                break

        return match_length

    def _evict_if_needed(self, incoming_bytes: int = 0, incoming_entries: int = 1):
        """Evict least recently used entries while memory usage is high, or while adding
        incoming_entries entries of incoming_bytes would take the cache over its size
        limits. After an update (incoming_entries=0) the updated, most recently used
        entry is kept."""
        if len(self.caches) == 0:
            return

        entries_kept = 1 if incoming_entries == 0 else 0
        evicted_any = False
        # Evict LRU entries until below the limits
        while len(self.caches) > entries_kept and self._over_limit(
            incoming_bytes, incoming_entries
        ):
            lru_index = self._last_used.index(min(self._last_used))
            evicted_tokens = len(self.prompts[lru_index])
            self._remove(lru_index)

            evicted_any = True
            logger.info(f"KV cache evicted LRU entry ({evicted_tokens} tokens)")

        if evicted_any:
            gc.collect()
            mx.clear_cache()

    def _over_limit(self, incoming_bytes: int, incoming_entries: int) -> bool:
        # The same on every rank: they all hold the same entries
        if len(self.caches) + incoming_entries > _MAX_ENTRIES:
            return True

        over_budget = sum(self._entry_bytes) + incoming_bytes > _MAX_BYTES
        local_pressure: float = get_memory_used_percentage()
        if self._group is None:
            return over_budget or local_pressure > _MEMORY_THRESHOLD

        # A cache hit changes how much of a prompt each rank prefills, so every rank must
        # evict the same entries: evict if any rank is under memory pressure or over its
        # budget (each rank holds different layers, so their entries differ in size).
        gathered = mx.distributed.all_gather(
            mx.array([local_pressure, float(over_budget)], dtype=mx.float32),
            group=self._group,
        )
        # On the CPU before the GPU ops below (see PipelineLastLayer)
        mx.eval(gathered)
        # .tolist() evals.
        worst_pressure, any_over_budget = cast(
            list[float], mx.max(gathered.reshape(-1, 2), axis=0).tolist()
        )
        return worst_pressure > _MEMORY_THRESHOLD or any_over_budget > 0


def _entry_nbytes(cache: KVCacheType, snapshots: list[CacheSnapshot] | None) -> int:
    total = sum(int(c.nbytes) for c in cache)
    for snapshot in snapshots or []:
        total += sum(
            int(state.nbytes) for state in snapshot.states if state is not None
        )
        if snapshot.mtp_hidden is not None:
            total += int(snapshot.mtp_hidden.nbytes)
    return total


def _clear_non_trimmable(c: ArraysCache | RotatingKVCache) -> None:
    """Empty a cache that cannot be trimmed, keeping its configuration."""
    if isinstance(c, ArraysCache):
        c.cache = [None] * len(c.cache)
    else:
        c.keys = None
        c.values = None
        c.offset = 0
        c._idx = 0


def trim_cache(
    cache: KVCacheType,
    num_tokens: int,
    snapshot: CacheSnapshot | None = None,
) -> None:
    for i, c in enumerate(cache):
        if isinstance(c, SnapshotCache):
            # It can only go back to a snapshot.
            if snapshot is None or snapshot.states[i] is None:
                raise ValueError(f"Cannot trim {type(c).__name__} without a snapshot")
            restored = copy_snapshot_entry(snapshot.states[i])
            assert restored is not None
            cache[i] = restored  # type: ignore
            continue
        # DeepSeek V4's cache can't trim its compressor state (its trim() is a no-op), so it
        # is restored from the snapshot like the other non-trimmable entries.
        if is_non_trimmable_cache_entry(c):
            if snapshot is not None and snapshot.states[i] is not None:
                restored = copy_snapshot_entry(snapshot.states[i])
                if restored is not None:
                    cache[i] = restored  # type: ignore
            elif isinstance(c, (ArraysCache, RotatingKVCache)):
                _clear_non_trimmable(c)
            elif isinstance(c, DeepseekV4Cache):
                cache[i] = DeepseekV4Cache(c.local.max_size)  # type: ignore
            else:
                # CacheList without a snapshot — zero each inner cache's state
                for inner in c:  # type: ignore[reportUnknownVariableType]
                    if isinstance(inner, (ArraysCache, RotatingKVCache)):
                        _clear_non_trimmable(inner)
        else:
            c.trim(num_tokens)


def encode_prompt(tokenizer: TokenizerWrapper, prompt: str) -> mx.array:
    """Encode a prompt string to token array.

    For chat-templated prompts (which have their own structure markers like
    <|im_user|>, <|im_middle|>, etc.), we should NOT add BOS/EOS tokens as
    that would corrupt the prompt structure.
    """
    # Chat templates define their own structure - don't add BOS/EOS
    prompt_tokens = tokenizer.encode(prompt, add_special_tokens=False)
    return mx.array(prompt_tokens)


def _entry_length(
    c: KVCache
    | RotatingKVCache
    | QuantizedKVCache
    | ArraysCache
    | CacheList
    | DeepseekV4Cache
    | SnapshotCache,
) -> int:
    # Use .offset attribute which KVCache types have (len() not implemented in older QuantizedKVCache).
    if hasattr(c, "offset"):
        return c.offset
    # For CacheList
    if hasattr(c, "size"):
        return int(c.size())  # type: ignore
    return 0


def cache_length(cache: KVCacheType) -> int:
    """Get the number of tokens in a KV cache."""
    return max((_entry_length(c) for c in cache), default=0)


def get_prefix_length(prompt: mx.array, cached_prompt: mx.array) -> int:
    """Find the length of the common prefix between two token arrays.

    Compared on the CPU: the token ids are small and already evaluated, while a comparison
    on the GPU waits for all the work queued ahead of it (the running batch's decode steps),
    once for every cached prompt a new request is checked against.
    """
    n = min(int(prompt.shape[0]), int(cached_prompt.shape[0]))
    if n == 0:
        return 0

    tokens: npt.NDArray[np.int64] = np.asarray(prompt, dtype=np.int64)[:n]
    cached: npt.NDArray[np.int64] = np.asarray(cached_prompt, dtype=np.int64)[:n]
    different: npt.NDArray[np.bool_] = np.not_equal(tokens, cached)
    if different.any():
        return int(np.argmax(different))
    return n


def get_available_memory() -> Memory:
    mem: int = psutil.virtual_memory().available
    return Memory.from_bytes(mem)


def get_memory_used_percentage() -> float:
    mem = psutil.virtual_memory()
    # percent is 0-100
    return float(mem.percent / 100)


def make_kv_cache(
    model: Model, max_kv_size: int | None = None, keep: int = 0
) -> KVCacheType:
    assert hasattr(model, "layers")

    if hasattr(model, "make_cache"):
        logger.info("Using MLX LM's make cache")
        return model.make_cache()  # type: ignore

    if max_kv_size is None:
        if KV_CACHE_BITS is None:
            logger.info("Using default KV cache")
            return [KVCache() for _ in model.layers]
        else:
            logger.info("Using quantized KV cache")
            return [
                QuantizedKVCache(group_size=CACHE_GROUP_SIZE, bits=KV_CACHE_BITS)
                for _ in model.layers
            ]
    else:
        logger.info(f"Using rotating KV cache with {max_kv_size=} with {keep=}")
        return [RotatingKVCache(max_size=max_kv_size, keep=keep) for _ in model.layers]
