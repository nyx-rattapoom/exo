# About this branch

`internal-use` is a fork of [`exo-explore/exo`](https://github.com/exo-explore/exo) `main`,
run on a two-node Apple M4 cluster as a pipeline-parallel inference server. It is the
**default branch** of this repository and the lineage the cluster is built from.

| | |
|---|---|
| Base | the 2026-10-14 rebase onto `exo-explore/exo` `main` @ `bc412e22`, then **merged** with `main` @ `a60b95698ca81737d367443674dd5563cbc9559b` (2026-11-06) on 2026-11-26 (`8f57e725`) |
| Upstream commits not yet merged | 0 as of 2026-11-26 (`git rev-list --count internal-use..upstream/main`) |
| Upstream PRs merged ahead of `main` | exo#2611 (tool-call heartbeat, head `22144ec0`), exo#2504 (malformed Qwen tool-call recovery, head `d146317d`), exo#2503 (a client cancel keeps the instance, head `b0f22504`), exo#2523 (MLX memory limit under the GPU working set, head `eb4d8c30`), exo#2609 / exo#2610 / exo#2608 (Qwen3.8-Flash-Next vision, sliced prefill, MTP + sparse decode attention; heads `8a3dff3c` / `4df6a34a` / `06d84177`); see below |
| mlx-lm | [`nyx-rattapoom/mlx-lm`](https://github.com/nyx-rattapoom/mlx-lm) **branch `internal-use`**, `uv.lock` at `6b431f1fa88047a0fb117889e1121f47db12be48`: upstream's own pin `ml-explore/mlx-lm` `6b572ab1` plus three patches |
| mlx (darwin) | **stock PyPI `mlx==0.33.0`** + `mlx-metal==0.33.0` (macOS 15 wheels), two releases ahead of upstream (upstream: builds `ml-explore/mlx` `v0.32.4` @ `36969c09` from source; not taken, see below) |
| mlx (linux) | upstream's packages, bumped with darwin: `mlx-cpu`, `mlx-cuda-1{2,3}==0.33.0` (upstream: 0.32.4) |
| mlx-vlm | PyPI, **`>=0.7.4` on darwin** (locked 0.7.4), upstream's `>=0.3.11` elsewhere (locked 0.4.4) |

Upstream exo pins stock `ml-explore/mlx-lm` `6b572ab1` and, on darwin, builds `mlx` from source.
This branch replaces both: `mlx-lm` with our fork, which is that same rev merged with three patches
(force_fused SDPA for head_dim 192/256, f32 GDN gate/beta, two batch-cache fixes; see its
[`FORK.md`](https://github.com/nyx-rattapoom/mlx-lm/blob/internal-use/FORK.md)), and `mlx` with the
PyPI wheel, two releases newer (0.33.0 vs upstream's 0.32.4; see the dependencies entry below). Everything else here is a fix or feature upstream does not have.

## The mlx-lm pin is load-bearing

`pyproject.toml:85` reads

```toml
mlx-lm = { git = "https://github.com/nyx-rattapoom/mlx-lm", branch = "internal-use" }
```

The pin is **by branch name**, on purpose: a bare rev on our own fork can be garbage-collected
out from under a future build the moment no ref points at it. That happened on 2026-08-09,
when the pinned rev `6c5c60f6` was left unreachable by an amend-and-force-push (see `6eedd008`).
The consequences:

- **Renaming or deleting mlx-lm's `internal-use` breaks every from-scratch exo build.**
- The pin *follows* that branch. `uv.lock` records a concrete SHA (`6b431f1f…`), so an existing
  lock stays reproducible, but any `uv lock --upgrade-package mlx-lm` picks up whatever is at
  the branch head. Do not treat mlx-lm `internal-use` as a scratch branch.
- Since the 2026-11-26 merge, repinning to plain `ml-explore/mlx-lm` `6b572ab1` builds and serves
  (upstream exo vendors DeepSeek V4 itself since exo#2509, so `mlx_lm.models.deepseek_v4` is no
  longer imported). It would drop force_fused, which is what lets 128k prefill fit on 24 GB
  (unfused OOMed 3/3 on mlx 0.32.2; 0.32.4 fuses only the first prefill chunk), and the f32 GDN
  gating. The relationship with upstream mlx-lm stays a merge into our fork, never a repin.
- mlx-lm's version comes from `git describe`. A tag on that branch that does not parse as a version
  (e.g. `backup/...`) breaks `uv lock` for exo, so mlx-lm backups are branches.

## What this branch diverges from upstream on

26 non-merge commits over `upstream/main` `a60b9569`, 35 files net (as of the 2026-11-26 merge).
SHAs below are the ones from the 2026-10-14 rebase, which the merge kept; the pre-rebase SHA follows
in parentheses where it differs.

- **Dependencies** (`pyproject.toml`, `uv.lock`, `python/parts.nix`; `0012375c`, `0a3bac20`, `1611a885`,
  repinned in `8f57e725`) — mlx-lm from our fork, darwin mlx from PyPI. `parts.nix` skips the source
  build for a wheel and merges `mlx-metal`'s dylibs into `mlx`. Upstream builds mlx `v0.32.4` from source;
  we take PyPI `0.33.0` (bumped 2026-12-24 from `0.32.5`, itself taken 2026-12-01 for mlx#4737, the ring backend `SocketThread` data race behind
  `EFAULT`/deadlocks in multi-node pipelines; the lock change is the four pins plus `mlx-metal`). 0.33.0 needs two more
  things: a uv `override-dependencies` entry, because mflux 0.17.5 declares `mlx<0.33.0`, and a `darwinSdkVersion` of 15.0 for
  the Python set in `parts.nix`, because 0.33.0 has no macOS 14 wheels and the nixpkgs default (14.4) then finds none; so a Mac
  needs macOS 15. **Image generation with mflux is untested on 0.33.0 and may break.** The wheel keeps the C++ build out of the closure and is what every number
  here was measured on. Measured 2026-08-30 (wheel vs the then rltakashige source build): decode tie,
  32k prefill +1.8 %, 128k fits. `0a3bac20`/`1611a885` (`645a9f04`/`504c672e`) still say "EXPERIMENT
  BRANCH ONLY — never merge"; the messages are stale, the code is production.
- **Earlier tool calls survive an unparseable last one** (`runner/llm_inference/model_output_parsers.py`,
  `137911e1`, the remainder of `f609a765`) — upstream #2394 (`75d8ad2b`) keeps the model's
  `finish_reason` for truncated/unparseable calls, which was the core of `f609a765`. One case was still
  lost there: a parsed call followed by an unparseable terminal call dropped the parsed one. `f609a765`'s
  full 10-case test file passes on this code; the edge case fails on plain upstream.
- **Tool calls as the request asks for them** (`api/tool_choice.py`, `runner/llm_inference/tool_parsers.py`,
  `runner/llm_inference/model_output_parsers.py`, `engines/mlx/vision.py`) — upstream ignores `tool_choice`,
  returns optional (`anyOf`/nullable) Qwen arguments as text, and drops pictures inside a tool's result.
  - Arguments take the type their schema leaves as the only reading; where text is allowed they stay text.
  - An answer cut off by the length limit inside a call keeps the finished calls before it, ends with
    `finish_reason: "length"`, and shows no raw tool text.
  - `tool_choice` `none` leaves the tools out of the prompt. `required`, or a named function, tells the model it
    must call (a named one is the only tool offered). Qwen4 with thinking off also starts its reply with the
    call's opening (`generator/forced_tool_call.py`): told only, it obeyed 2 times in 9. This is not
    constrained decoding, so the model can still fail to give a valid call. **Then the request fails**: HTTP
    400 with code `tool_use_failed`, or, when streaming, an error event after the text already sent. A request
    with `auto`, `none` or no `tool_choice` never ends that way: a text answer is a normal answer there. Gated
    by `test_tool_choice.py` and `test_qwen4_forced_tool_call.py`.
  - For calls in Qwen3-Coder's format, a tag counts only where a real call can start or end
    (`runner/llm_inference/tool_call_tags.py`): `<tool_call>` needs a `<function=` after it (while thinking, one
    of the request's functions), and `</tool_call>` needs a closing tag before it, or the end of the reply or
    another call after it. A whole call quoted in an argument is part of the argument. Two things stay
    undecidable: a loose `</tool_call>` in an argument right before a quoted call, and a complete call to a real
    function recalled while thinking, which counts as a call. Gated by `test_quoted_tool_tags.py`.
  - Whole numbers for an integer or number argument keep every digit; mlx-lm's parser rounds them above 2^53.
  - Arguments in the history that aren't a JSON object reach the template as `{"invalid_arguments": "<what was
    written>"}`: Qwen4's takes only an object, so one broken call failed every later request of its conversation.
    Gated by `test_qwen4_broken_call_history.py`.
- **No part of a stop sequence reaches the client** (`generator/stop_sequences.py`, used by `generator/generate.py`
  and `generator/batch_generate.py`; 2026-12-27) — upstream sends each token's text at once and can't take back the
  start of a stop sequence that a later token completes: with stop `END`, the tokens `abcE`, `N`, `Dt` gave
  `abcEN`; now `abc`. Tokens that may be the start of one wait, whole, until that is decided, and the reply is cut
  at the sequence that is complete first. Token counts, log probabilities and the token a reply stops at stay the
  same. Not covered: gpt-oss, whose parser makes the text from token ids. Gated by `test_stop_sequences.py`.
- **A random seed per request, and `max_completion_tokens`** (`api/main.py`, `api/adapters/chat_completions.py`)
  — upstream samples every request without a seed with 42, so asking again gave the same answer, and ignores
  OpenAI's newer name for `max_tokens`. The API node picks the seed before it sends the request, so all devices
  sample the same tokens. The scripts in `bench/` send `seed: 42` to stay comparable from run to run.
- **Streamed usage in its own `choices: []` event** (`api/adapters/chat_completions.py`, `api/main.py`,
  `3c11bf39` (`14e2a298`)) — upstream has the `stream_options.include_usage` request field but not the
  event. With `stream_options.include_usage`, the finish chunk no longer carries `usage`; a trailing
  `choices: []` event does, per the OpenAI spec. Upstream puts it on the finish chunk, which LiteLLM
  ignores: it falls back to its own tokenizer, logs roughly half the real `prompt_tokens` and no
  `cached_tokens`, so every streamed request read as a prompt-cache miss. Without `include_usage` the
  stream is unchanged. Gated by `TestStreamUsageChunk` in `test_chat_completions_stream.py`.
- **mlx-vlm ≥ 0.7.4 on darwin** (`pyproject.toml`, `uv.lock`; upstream locks 0.4.4) — 0.4.4's vision
  towers pass an `mx.array` as `repeats` to `mx.repeat`; the rltakashige mlx fork accepted that, stock
  mlx raises `TypeError`, and `batch_generate.submit` catches it and silently serves the request
  text-only (HTTP 200, `prompt_tokens` without image tokens, a hallucinated description). Vision was
  therefore broken from the 2026-08-30 stock-mlx move until 2026-09-30, first fixed by a nix patch of the
  0.4.4 wheel (`e961c4c6`, since removed) and then by this bump, which carries upstream's own fix
  (`Blaizzy/mlx-vlm@1249c7db`). The constraint is **split by platform marker** (upstream's Linux CUDA split pinned mlx 0.32.0
  wheels when it was added, and 0.7.4 needs ≥ 0.32.2); linux keeps upstream's `>=0.3.11`.
  Darwin runtime additions: `mlx-audio`, `llguidance`, `sounddevice`, `websockets`, `scipy`, and the forced
  `starlette` 0.50 → 1.7 / `fastapi` 0.128 → 0.142 bump under exo's own API server; `datasets`/`pandas`/
  `pyarrow` drop out. `httpx2` is in the `dev` group only so starlette 1.x's `TestClient` stays typed.
  Measured: vision output byte-identical to the patched 0.4.4, 32k throughput and peak a tie.
- **Native MTP speculative decoding** (`engines/mlx/mtp/`, `generator/generate.py`, `utils_mlx.py`,
  `builder.py`; `67d4d4c7`…`fb0f5bc9` (`7ee12061`…`ad48d3eb`)) — opt-in with `EXO_MTP_DRAFT=K` (default
  0 = inert, byte-identical behaviour). Loads the checkpoint's Qwen3.5/3.6 MTP head from an
  `mtp*.safetensors` sidecar on the LAST pipeline rank, primes it from the trunk's final-norm output
  during prefill, drafts K tokens per round (broadcast by `all_sum`), verifies them in one multi-token
  trunk forward through the normal pipeline wrappers, and rolls GatedDeltaNet conv/SSM state back
  exactly by re-running the kernel over the accepted prefix (`gdn_rollback.py`). Forces
  `SequentialGenerator` (batch size 1). Tokens are sampled from the trunk's own logits, so the output
  distribution is unchanged. Gated by `test_mtp_head.py` / `test_mtp_gdn_rollback.py`. Head:
  TensorFold's naive 4-bit g64 sidecar measured 0.883 K=1 acceptance vs 0.886 for bf16 (2026-10-04).
  **Per-card since 2026-10-05**: `ModelCard.mtp = {draft_tokens, head_file}` turns MTP on for ONE card's
  instances. The runtime attaches to that instance's model, and `builder.generates_in_batches` returns
  False when a runtime is attached (otherwise upstream's rule: `EXO_NO_BATCH`, then the architecture
  registry's `batched_generation`), so every other card keeps `BatchGenerator`.
  `ModelCard.weights_repo` lets such a card serve another card's weights directory without a second
  download or any Hugging Face fetch for the alias id: `ModelCard.weights_card()` returns the target
  card's identity, and the download coordinator (`download/coordinator.py`: transfer plan, idle status,
  directory) and the worker's existing-model check (`worker/main.py`) use it; `utils_mlx` loads and
  tokenises from `weights_model_id()`. `EXO_MTP_DRAFT` still overrides per runner for trials;
  `EXO_MTP_DRAFT=0` is the kill switch. Sidecar loader heals zero-centred RMSNorm gains per tensor
  (entries below −0.05) and casts fp16 sidecars to bf16; handles numbered-expert, pre-stacked and
  unprefixed head-only layouts. Cards with `mtp = None` and no `weights_repo` take the unchanged code
  path. Gated additionally by `test_model_card_mtp_alias.py`, `test_weights_alias.py`,
  `test_mtp_per_card.py`. Adapted to mlx-lm `6b572ab1` in the merge: the verify pass's q/k norm is
  mlx-lm's `normalize_qk` (`gdn_rollback.py`), and the head primer reads `KVCache.keys_and_values()`
  (`2aa33f26`) because `KVCache.state` became `(keys, values, offset)`. The stale stub
  `.typings/mlx_lm/models/cache.pyi` hid that from the type gate; it now declares both.
  **Draft gate + park for K=1** (`mtp/draft_policy.py`, issue #1, 2026-12-06): the drafting rank
  sends a draft only when Qwen4's `DraftGate` says it pays for its verify row (round costs timed per
  context band, acceptance learned per bin of the head's top-1 probability); a skipped round is a
  plain one-token step (sentinel `-1` in the draft broadcast, no GDN capture or rollback). oMLX's
  park rule (`batch_policy.py`) stops running the head for 128 rounds (doubling to 4096) when
  drafting loses to plain decode 16 decisions in a row, or by >10 % 4 in a row; the head catches up
  on the skipped positions in chunks of 512 afterwards; each request starts unparked. `EXO_MTP_ORNITH_GATE=park` (default) |
  `gate` | `off` (a draft every round, as before). Gated by `test_mtp_draft_gate.py`.
- **Discovery diagnostics** (`rust/networking/`, `a97df660`, `a88d44bb` (`c6d816b6`, `a1497c07`)) —
  `AddrInUse` re-join keeps the interface (upstream's `discovery.rs` still drops it into `_ => {}`), and
  `EXO_ZENOH_LOG` exposes zenoh logs (`init_zenoh_log()` runs before upstream's `ClusterKey::new`). Inert unset.
- **Prefix-cache recency only for continuations** (`engines/mlx/cache.py` `get_kv_cache`,
  `test_prefix_cache_recency.py`, `4a49c396`, 2026-10-24) — upstream marks the matched entry as used on
  every lookup, even one that only shares a system prompt and then adds its own entry. A stale entry every
  new session matches stays most-recently-used, so when the byte budget binds, two live sessions evict each
  other every turn (measured: 86k vs 36k tokens prefilled, +81 % time to first token). Only a hit that
  reaches the entry's end (minus the 2 tokens prefill leaves out) refreshes it now. The rule depends only on
  tokens and entries, so every rank evicts the same entry. A no-op under our default memory threshold.
- **exo#2434 cherry-picked: prefix-cache memory bounds** (`engines/mlx/cache.py`, `utils_mlx.py`, `dce08202`,
  2026-10-24; not in upstream as of `a60b9569`) — `mx.set_cache_limit(1GB)` at model load, eviction threshold
  `min(0.94, 1 - 4GB/total)` (0.70 → 0.833 on 24 GB), evict after updates too. Measured: +2.5 GiB free per node at the
  128k peak and during agent work; cache reuse and 128k speed identical; 32k decode −1.5 % mean over 4 pairs (noise ±2.5 %).
  🔴 **Depends on the recency fix above.** Without it, #2434 removes the memory-pressure evictions that hid the LRU bug,
  and interleaved sessions re-prefill 2.4× the tokens. Never keep one without the other.
- **One copy of a conversation's cache** (`engines/mlx/cache.py` `KVPrefixCache`, `generator/generate.py`
  `mlx_generate`; 2026-12-24; not upstream) — a saved cache was a deepcopy, which shares its buffers only until the
  request writes on: from the first written token, and again while a follow-up was read, the whole conversation existed
  twice (1.55 / 1.86 GB more per node for Qwen4-35B at 128k on two nodes, measured with the cache classes alone). Now
  the entry and the request hold the same KV caches, the entry with its own length, and the request only writes after
  it; at the end, cancelled or not, the entry is cut back to that length, and after an error it is dropped. A follow-up
  that will update its entry cuts it to the restore point first (at most 4096 tokens, else it copies as before). Only
  for requests that run alone (`mlx_generate`) on models whose caches are all `KVCache` or `ArraysCache`; batches, a
  remote prefill, an attached MTP runtime and other cache kinds still copy. An entry keeps the room its reply took, and
  counts it. Gated by `test_qwen4_lent_cache.py` and `test_a_lent_entry_is_what_a_copy_would_be` (bit for bit as copies).
- **The reply stays in the prefix cache** (`engines/mlx/cache.py` `KVPrefixCache.keep_reply`, `EXO_KEEP_REPLY`;
  2026-12-25; not upstream) — an entry ended with the prompt, so a follow-up read the model's own reply again. With the
  switch on, a finished request's entry also covers the reply, with one more recurrent-state snapshot at its end. A
  next prompt goes on from there only if it repeats the whole reply token for token; else from the end of the prompt,
  whose snapshot stays. The ranks compare length and reply in the all_gather that replaces the barrier after a reply;
  if they differ, or the reply ended inside a guess-ahead step, the entry stays as it was. Only for lent entries (see
  above). Measured on two Mac minis with Qwen4-35B oQ4h against `ec547136`, one agent session per side, driven by the
  model: a follow-up's first token after 0.87 s instead of 1.83, 5,885 tokens read in 42 follow-ups instead of 19,271;
  108 of 108 replies kept; one snapshot is 32 MB per node. Greedy answers after a kept reply can be worded differently:
  the reply's numbers come from steps of one to three tokens, not from a prefill chunk. Behind kept replies the scores
  were 0.317 from a 32-bit reference (KL, 1,049 positions in two stretches of the session), read again 0.326: no
  measurable difference (95 % range −0.069 to +0.050; one stretch on the worse side, one on the better). Off by default.
- **A request ends once and is let go** (`runner/llm_inference/batch_generator.py` `_RequestQueue`; 2026-12-27; not
  upstream) — both engines kept every request (prompt, tools, pictures) for as long as the runner lived. The one-at-a-time
  engine also started a waiting request that the ranks had agreed to cancel, reported a cancellation again at every step,
  and reported the cancelled request it was writing as complete too. In the batch engine a request cancelled in the step
  it finished got both ends, and a cancel-all dropped waiting requests without a word, so the runner waited for them for
  good. Now an agreed cancellation takes the request out of the queue at once, every request gets one end, and nothing of
  it stays. A cancel-all becomes the ids all ranks know at that point; the flag it was before was cleared by the next
  request, on each rank at its own time, and the ranks could go different ways. Tested on a Mac mini with fakes and tiny
  models (MLX 0.32.5): of 35 cases with two engines in step, 29 fail before and none after; 1,000 requests per rank leave
  1,000 in memory before and 0 after. Gated by `test_finished_requests_are_let_go.py`.
- **Each picture encoded alone and remembered** (`engines/mlx/vision.py` `VisionProcessor`; 2026-12-25; not upstream) —
  one key stood for all pictures of a request, so each new screenshot in a chat encoded every earlier one again, all at
  once. Now each picture is encoded alone, finished before the next, and kept under its own size and pixels: the last 32,
  or as many as the request has if that is more. Measured on 2026-12-24 on a Mac mini with Qwen4-35B (`10444788` plus this
  change): 16 pictures need 0.78 GiB of extra memory instead of 3.7, in the same 34.5 s, and all 35,164,160 values are
  bit-equal; a chat's next request encodes only its new pictures (2 of 16 in 3.9 s). Kimi's tower attends over all
  pictures at once, and encoding them alone is not shown to be bit-equal, so its pictures still go together under one
  key. Gated by `test_vision_feature_cache.py`.
- **`ArraysCache.state` tripwire** (`engines/mlx/tests/test_cache_state_compat.py`) — the `.cache`-not-`.state`
  fix itself is upstream now (see below); the test stays as the gate, since the type checker cannot see the
  tuple shape. Since the merge it also accepts `None` `left_padding`/`lengths`.

- **Qwen4 MoE (Qwen4-35B-A3B)** (`models/qwen4/`, `vision.py`, `scripts/`; 2026-12-04/05, on top of
  exo#2608–#2610, see the PR table below; not upstream) — config `model_type: qwen4_moe` is the `qwen4_exp` architecture:
  `Qwen4MoeModel` + registry, the per-head n-gram table layout of mlx-community's conversions, the vision tower
  under `model.vision_tower.` with its Conv3d patch embedding unflattened, the template's reasoning efforts
  (`xhigh/high/low/off`), the MTP converter mirroring the trunk's quantization, a built-in card. `sanitize` undoes
  mlx-lm's conversion (`block_inject_weight` merged into `input_mix_weight_down`, zero-centred norm gains folded
  to `1 + w`): unfixed, the load misses 80 tensors and every q/k/indexer/HC/PLE norm silently computes `2 + w`.
  The MTP head's `observe` embeds through `patch_embed_tokens`'s `__wrapped__` (the vision request's patched
  embedding is stateful). Opt-in n-gram knobs: `EXO_NGRAM_PACKED=1` reads a row-interleaved copy written by
  `scripts/pack_ngram_table.py` to `~/.exo/ngram/<model>/` (not used if the checkpoint files changed since; proven
  bit-identical to the checkpoint's rows; without a usable copy the rows are read from the checkpoint, with a warning,
  since 2026-12-10), `EXO_NGRAM_STATS=1` logs read times. A call of at least 16 unique row ids (a prefill chunk's, and
  since 2026-12-19 a decode step's 16 or an MTP verify's 48) has its pages read ahead first, 32 reads in flight
  (`EXO_NGRAM_READAHEAD=0` turns it off; 2026-12-11): the rows are the same bytes, a cold chunk's read is about 10x
  faster; a warm step pays ~0.2-0.4 ms for nothing (see `_READAHEAD_FROM` in `qwen4_exp.py`). A card's `ngram_table` (2026-12-10)
  names another repo to read the table from (only its table files are downloaded; the packed copy is then under that
  repo's dir name): the built-in card reads oMLX's oQ8e conversion's (8-bit, group 32; since 2026-12-10, before that
  mlx-community's 8-bit: about 12 % less error against BF16 at the same speed and memory).
  Since 2026-12-10 Qwen4 is its own `qwen4` family (cards in `inference_model_cards/qwen4/`); the `qwen4_exp` model,
  its sharding and post-load step, which Qwen3.8-Flash-Next (the `qwen3` family) also uses, live in `models/qwen4/`.
  Third-party packs (fork issue #7; 2026-12-10) load from a plain download. oMLX's
  `mlx-community/Qwen4-35B-A3B-oQ4e-mtp` has a built-in card (`trust_remote_code = false`, its own n-gram table);
  the MTPLX packs (`Youssofal/Qwen4-35B-A3B-MTPLX-*`) have none but load the same way. `sanitize` also detects folded gains
  on their own (MTPLX keeps `block_inject_weight` apart but folds the gains); an n-gram `weight_scale` of 1 (oQ) is
  accepted; MTPLX's separate `ngram-table.safetensors` is read (and packed). Without a converted head in
  `~/.exo/mtp/`, the MTP head comes from the checkpoint (an `mtp.safetensors` sidecar or `mtp.*` in the index, folded
  gains unfolded; `qwen4_exp_mtp.head_weights`; one that doesn't load as stored, e.g. Qwen's fused experts, is skipped
  with a warning). The tokenizer comes from `tokenizer-compat/` when there is one, and for
  a card without `trust_remote_code` a Python-only tokenizer is written from its `tiktoken.model` with Qwen4's
  tokenizer-compat chat template (`engines/mlx/tokenizer_files.py`); the vision path passes the card's
  `trust_remote_code` to the image processor loaders instead of `True`. A row cache and a pipeline
  layer-split override were tried and removed (slower; the 18/22 split runs out of memory at 128k). Measured:
  128k + MTP + vision pass at the default 20/20 split; prefill ~half Ornith's, 128k decode +17 %.
- **Turn-boundary recurrent-state checkpoints** (`engines/mlx/cache.py`, `generator/generate.py`, `mtp/decode.py`,
  `models/qwen4/qwen4_exp.py`, `test_turn_checkpoints.py`; 2026-12-06; not upstream) — for hybrid models (a top-level
  `ArraysCache`) whose tokenizer has `<|im_start|>` (Qwen3.6/Ornith and Qwen4, also Qwen3-Next/Qwen3.5-style hybrids)
  prefill also ends a chunk and snapshots the GDN/`ArraysCache` state at the end of the system prompt (the root,
  pinned: after every leading system message, since Qwen4's template puts the effort and tools in one of their own;
  only when at least 512 tokens) and at the last `<|im_start|>`, besides every chunk end. A next turn whose template
  rewrote the last turn's header or thinking used to resume at the chunk end before it (up to 2,048 / 4,096 tokens
  earlier). Cuts come from the token ids, so both pipeline ranks stop at the same places. Each entry keeps the root,
  the newest prompt tail, the newest 8 turn boundaries and 4 chunk ends. Without that bound, a 100k-token entry held
  ~50 chunk snapshots. A new chat restored at another chat's root gets an entry of its own, whose snapshot at the root is
  tagged root, instead of replacing that chat's entry. Snapshots keep the MTP head's input at the cut, so after a restore the head's first pair is exact: the
  Qwen3.5-arch primer pairs it with the first new token, and qwen4_exp trims the stale pair a restore leaves and
  re-forms it (`spec_restore_head`). `EXO_TURN_CHECKPOINTS=0` restores the old behaviour; it decides where every
  pipeline rank cuts its prefill chunks, so set it identically on every node of an instance. Pure-KV models are
  unchanged.
- **Int8 recurrent-state snapshots** (`engines/mlx/state_codec.py`, `engines/mlx/cache.py`, `generator/generate.py`,
  `test_int8_snapshots.py`; 2026-12-12; not upstream; splash's state codec) — `EXO_SNAPSHOT_INT8=1` stores the GDN
  recurrent state (the 4-d float `ArraysCache` entry) of every prefix-cache snapshot as int8 codes with one bf16 scale,
  max|x|/127, per 32 values of a row: about 1.06 bytes per value instead of 4, within 0.504 of a step of the original.
  Conv states, Qwen4's PLE context and the MTP head's input stay exact. Restores decode it (`copy_snapshot_entry`), so
  a hit is not bit-exact; the cache prefill leaves for decoding never is encoded. With it on, prefill keeps a chunk-end
  snapshot only 4,096 tokens or more after the one before (turn boundaries, the root and the tail as before), and an
  entry keeps 3x the turn boundaries and chunk ends (24 and 12). Off by default until a cluster A/B; it decides which
  snapshots exist, so set it identically on every node of an instance. In both modes, with turn checkpoints on, prefill
  now drops as it goes the chunk-end snapshots the entry would not keep: before, a 128k pipeline prefill held one exact
  snapshot per 2,048-token chunk (~64) until the prompt was read; the entry keeps the same ones as before. Measured on
  Qwen4 oQ4e at 127k (2026-12-12): min free per node 10 % / 7 % (production) → 18 % / 17 %, peak wired −1.6 GiB per
  node, output bit-identical to production, speeds and follow-up TTFT unchanged. int8 added only ~0.15 GiB per node
  more (an entry keeps ~8–15 snapshots), and greedy text after an int8 hit parted from the cold read after 8–16 tokens
  instead of 20–38 for an exact hit, so it stays off. The reply probe logs, for each prompt that
  continues an entry, how many tokens of that entry's decoded reply it repeats (`Reply probe:`), the hit a snapshot at
  the end of the reply would get; it stores only the token ids, and `EXO_REPLY_PROBE=0` turns it off (on by default).
- **Prefill memory limit** (`utils_mlx.py` `PrefillMemoryLimit`, `generator/generate.py` `prefill`,
  `test_memory_limit.py`; 2026-12-12; after oMLX `utils/metal_sync.py` `set_chunk_memory_limit` and its
  `_chunk_backpressure`; not upstream) — exo#2523 (below) sets MLX's memory limit to the working set − 2 GiB, but
  production overrides it with `EXO_MLX_MEMORY_LIMIT_GB=20` (the whole 20 GiB working set) because 18 GiB slowed decode.
  That left prefill, where a lazy chunk queues the most intermediates, no margin. While `prefill()` reads a prompt the
  limit is now the working set − 2 GiB (`EXO_MLX_PREFILL_MEMORY_LIMIT_GB` overrides it, `0` turns it off), raised after
  each chunk to keep 512 MiB above the memory MLX holds, never above the runner's limit, which comes back when prefill
  ends or is cancelled. With the runner's default limit the two are equal and nothing changes. MLX only waits on the
  limit, so results are the same. Measured on Qwen4 oQ4e (2026-12-12, two-node cluster, 33k-127k prompts) against
  production: logprob probes identical, prefill/TTFT/decode and min free / peak wired / peak GPU in-use (17.58 GiB on the
  busier node) unchanged. At these sizes it does not change the peaks; it keeps a margin for heavier states (more
  prefix-cache residency, longer prompts). Memory-aware chunk sizing is now an opt-in companion; see
  [configuration](README.md#environment-variables) and the [planner's sizing contract](src/exo/worker/engines/mlx/prefill_chunks.py).
- **Forward submitted in parts** (`sharding/submit.py`, `Architecture.submit_forward_in_parts`; 2026-12-06; from
  strata-mlx `engine.py` `SUBMIT_EVERY`, its experiment e57; not upstream) — for Qwen3.6 MoE (`qwen3_5_moe`) and
  Qwen4 MoE (`qwen4_moe`), a `SubmitPartLayer` after every 6th layer of each pipeline stage (never its first
  or last) `mx.async_eval`s the hidden state, so the GPU runs the layers built so far while the CPU builds the rest.
  Same graph, same bits. `EXO_SUBMIT_EVERY` sets the layers per part, `0` turns it off. Not under tensor
  parallelism (a rank would start its GPU before the others reach the all-reduces). strata-mlx measured −2.4–3.0 ms
  per one-token pass on an M4 Max.
- **Sparse prefill attention for Qwen4** (`models/qwen4/qwen4_exp.py` `Attention._prefill`,
  `QSAIndexer.select_cells`; 2026-12-07; after strata-mlx `attention.py`; not upstream) — once a prefill chunk's keys
  (cached plus new) reach `EXO_QSA_SPARSE_PREFILL_FROM` (default 36864, where the two paths cross on an M4; strata-mlx
  uses 12k on an M4 Max), each query row attends to the keys the indexer
  selects for it, gathered (its 512 blocks of 4 plus the keys of its own incomplete block: at most 2,051, however long
  the context), instead of a boolean mask over every key. The dense masked path costs O(context) per row; the gathered
  one a constant. Rows gather in parts of about `EXO_QSA_SPARSE_PREFILL_BYTES` (256 MiB: the indexer's selection and
  twice the gathered keys and values, the peak measured on an M4), so the peak is bounded at any length. With 512 MiB
  parts the 2026-12-08 cluster A/B ran out of GPU memory at a 159k-token prompt under the 20 GiB MLX limit. The
  selection is the same; attention sums the same terms in another order. Below the threshold, with an explicit mask
  array and for decode/verify steps (`EXO_QSA_SPARSE`) nothing changes. `EXO_QSA_SPARSE_PREFILL=0` restores the dense
  path. On the two-node M4 cluster (2026-12-08, against production) Qwen4 prefill was equal at 4k-16k, 4 % slower at
  32k (in the dense chunks, cause not found), +10 % at 64k, +49 % at 128k and +81 % at 160k (time to first token 20.5 →
  11.4 min); peak memory, decode and Ornith were unchanged. Gated by `test_qwen4_exp_sliced_prefill.py` (parity with the
  dense path across chunk and part boundaries, at the threshold edge and on two pipeline stages).
- **Prefill leaves out what nobody reads** (`sharding/pipeline.py` `patch_pipeline_model`, `models/qwen4/qwen4_exp_mtp.py`
  `Qwen4ExpMTP.remember`; 2026-12-22; not upstream) — two pieces of work were done for every prompt chunk and thrown
  away. The last cache entry depended on the chunk's logits, so every pipeline rank computed the scores of the whole
  vocabulary at every prompt token (1 GB per 2,048 tokens on Qwen4); during prefill it no longer does, for any model:
  the layers evaluate their own sends and receives. And the MTP head ran its attention to fill its cache (evaluated part
  by part at long context); `observe` now only stores the cache rows. Same bits: caches, logits, drafts and tokens.
  Gated by `test_prefill_logits.py` and `test_qwen4_exp_mtp.py`; the speed and memory at 128k are not measured yet.
- **Prefill waits less: 2 GiB attention slices and n-gram rows read a chunk ahead** (`models/qwen4/qwen4_exp.py`
  `attention_slices`, `_RowsAhead`, `generator/prompt_ahead.py`; 2026-12-24; not upstream) — two changes to Qwen4's
  reading speed, each off on its own. `EXO_ATTN_SLICE_BYTES` now defaults to 2 GiB (`1073741824` restores 1 GiB): the
  dense prefill path cuts a 2,048-token chunk at 32k keys into about half as many slices and waits for each. From
  `EXO_QSA_SPARSE_PREFILL_FROM` keys on, that setting is not used. MLX attends slices of up to 8 rows with kernels that sum
  in 16 bits, so a plain change of the slice size changed the answers; `attention_slices` keeps exactly the rows that
  1 GiB slices leave over in such a slice. And while the GPU works on a chunk, a helper thread reads and unpacks the next
  chunk's n-gram rows, which the PLE stage's GPU used to wait for (0.12 s a chunk on code, 0.20 s on prose;
  `EXO_NGRAM_PREFETCH=0` turns it off). `prefill()` announces the prompt to a model that has `announce_prompt`; the rows are
  used only for a chunk that asks for exactly those row ids, one chunk at most is held, a cancelled prompt drops it
  without waiting, and an error of the read is raised by the chunk that needs it. Checked on an M4 with the real weights
  and two 32k prompts: with both changes, every layer's output has the same bits as before. Live at 32k, reading went from
  452 to 461 tok/s on code and from 448 to 461 on prose with the rows read ahead alone (two runs each), and to 460 and 453
  with the slices alone (one run each). Gated by `test_qwen4_ngram_prefetch.py` and `test_qwen4_exp_sliced_prefill.py`.
- **Exact sparse prefill attention for Qwen4** (`models/qwen4/qsa_exact.py`, `models/qwen4/qwen4_exp.py` `Attention._prefill`,
  `QSAIndexer.select_tiles`; 2026-12-24; the kernel's operations are those of `steel_attention` in MLX 0.32.5 and 0.33.0, whose source is the same; not upstream) —
  from 4,096 keys until prefill gathers (`EXO_QSA_SPARSE_PREFILL_FROM`, 36864), a chunk attends
  only to the keys the indexer selects, read where they lie in the cache, instead of scoring every key and masking most of
  them. The Metal kernel repeats the dense kernel's arithmetic in its order and leaves out only the tiles in which nothing is
  selected, which add 0 there: the output has the same bits. It runs only where MLX would attend with the kernel it copies
  (`qsa_exact.serves`: Qwen4-35B-A3B's shape in bf16, a GPU before the M5's and not an Ultra, `force_fused` on). Slices of up
  to 8 rows stay with MLX, whose vector kernels round differently; prefill that gathers and decode have a kernel of their own
  (next entry).
  `EXO_QSA_EXACT=0` restores the dense path. Checked on an M4 with the real weights and two 32k prompts, on to 36,800 keys:
  none of 1.5 billion attention outputs differ. Live on the two-node M4 cluster at 32k (two runs each, with the 2 GiB slices
  and the n-gram rows read ahead, against production without the three): 452 → 612 tok/s on code and 448 → 610 on prose, the
  same answers character for character, decode and reported peak memory unchanged. (Prose has a few known texts, depending on
  the drafter's step sizes; that is so without this kernel too.) At 128k, one run each in one turn: 338.5 → 365.0 tok/s, the
  same answer, and the second Mac's peak 19.83 → 20.43 GB; which of the three changes takes the 0.6 GB was not measured (this
  kernel does not run past 36,863 keys). Lowest free memory there was 15 % both times. Gated by
  `test_qwen4_exp_exact_prefill.py`; its comparison of the bits needs an M4: **run it there after every MLX update**.
- **Qwen4 reads the selected keys in place past 36,864 keys and in decode** (`models/qwen4/qsa_in_place.py`,
  `models/qwen4/qwen4_exp.py` `Attention._prefill`, `Attention.__call__`, `QSAIndexer.select_slots`; 2026-12-25; the kernel's
  operations are those of `sdpa_vector` in MLX 0.32.5 and 0.33.0, whose source is the same for bf16; not upstream) — prefill from `EXO_QSA_SPARSE_PREFILL_FROM` keys on, and
  decode used to copy each row's selected keys and values (up to 2,051) out of the cache before
  attending to them. The Metal kernel looks each key up through the row's list instead and sums in the same order, so the
  output has the same bits. The match is proven for MLX 0.33.0 on an M4 (`applegpu_g16g`) only: with any other version or GPU
  `serves_in_place` says no and exo gathers as before, so after an MLX update run `test_qwen4_exp_in_place.py` on an M4 and
  then raise `PROVEN_MLX`. `EXO_QSA_EXACT=0` turns this off too. On 0.33.0 the real-weights comparison below again gave 0
  differing numbers, and one 128K text was read at 572 tok/s. Measured 2026-12-25 with MLX 0.32.5: on one M4 with the
  real weights and text, 0 of 152 million output numbers differ over 6 attention layers up to 65,576 keys. On the two-node
  cluster, gathering against in place on one load (three runs of 512 tokens each, the same words every time), decode at 4k
  went 46.0 → 49.8 tok/s (code) and 42.4 → 45.8 (prose), at 32k 40.6 → 43.9 and 31.7 → 34.5, so 8-9 % faster. A 128k
  prose prompt (126,970 tokens, prefix cache on, one run each on a fresh start, the same 512 tokens): prefill 367.8 →
  563.5 tok/s, decode 34.3 → 37.6, exo's highest footprint 17.5 → 17.0 GB on the first stage and 18.1 → 17.7 on the last.
- **Fused MoE router** (`engines/mlx/moe_router.py`, `patches/fused_moe_router.py`, `models/qwen4/qwen4_exp.py`
  `SparseMoeBlock`; 2026-12-08; after oMLX `patches/qwen35_moe_router.py`; not upstream) — for rows of up to 8 (decode
  and MTP verify) on a Metal GPU stream, one `mx.fast.metal_kernel` launch per row, on that stream, does the top-k,
  gather and renormalisation that follow the router softmax (mlx-lm's `Qwen3NextSparseMoeBlock`, so Qwen3.6/Ornith and
  its MTP head, and Qwen4). It keeps the composed ops' experts, order and score bits: MLX's GPU `argpartition` (0.32 and 0.33.0) is
  its stable merge sort, and the sum runs in the output order in the input dtype; Qwen4 keeps float32 routing. oMLX ties
  to the higher index and renormalises in float32, so its scores can differ by an ulp. A forward on a CPU stream (MLX's
  CPU partition can order the experts differently), a rank-one `[experts]` input (MLX sums it with its all-reduce, in
  another order), longer inputs and a block with its own `sharding_group` keep the composed ops.
  `EXO_MOE_FUSED_ROUTER=0` restores them everywhere. Measured 2026-12-08 against production (`test_moe_router.py` gates
  the parity): Ornith's 1k decode, whose outputs are byte-identical across arms, was 1.2 % faster in client ms/token
  (paired by prompt, the same on all four prompts); in a single process on an M4, a 20-layer stage at 1k context took
  16.57 → 16.38 ms (Qwen4) and 12.51 → 12.50 ms (Ornith) per one-row pass, 23.71 → 23.33 and 18.19 → 17.89 ms per
  three-row pass. 32k-128k decode, prefill, peak memory and the outputs were unchanged on the two-node cluster. The
  drafting rank's logged step times also fell (Qwen4 one-row 1.5-3.2 %, Ornith two-row 0.5-1.1 %), but those are the MTP
  gate's running estimates, which carry over between requests (one logged a 2-row time with no 2-row step in it), not
  per-request timings. oMLX measured ~51 → ~5 µs per layer on an M3 Ultra; on the M4 pipeline the step is GPU bound.
  oMLX's MoE gate/up fusion (one `gather_qmm` for gate and up) was measured in the same A/B with no gain (neutral to
  1.3 % slower per step than the router alone, Ornith's MLX peak up to 0.14 GiB higher) and is not shipped.
- **Compiled Qwen4 hyper-connections** (`models/qwen4/qwen4_exp.py` `GatedResidual.mix`, `add_to_streams`,
  `precompile_hyper_connections`; `loading.py`; 2026-12-19; not upstream) — a hyper-connection call of at most
  `HC_COMPILE_MAX_ROWS` (4) rows (decode, MTP verify and draft) runs as one `mx.compile` graph instead of a launch per
  op; longer calls (prefill) keep the plain ops. The post-load hook traces row counts 1-4 for every `GatedResidual` of
  the model and the MTP head, in the streams' dtype, so no request pays the tracing. `EXO_QWEN4_HC_COMPILE=0` runs the
  plain ops everywhere. Measured on the two-node cluster: decode +1.8 % tok/s (+2.1 % at 4k, +1.2 % at 32k, +1.6 % at
  128k), outputs bit-identical on all 18 checks, no memory, prefill or load-time cost. Gated by
  `test_qwen4_exp_hc_compile.py` (compiled vs plain at rows 1-4, the kill switch, a weight update after tracing).
- **Overlapped Qwen4 MTP decode** (`generator/mtp_overlap.py`; `sharding/pipeline.py` `receive_ahead`, `one_way`;
  `models/qwen4/qwen4_exp.py` `spec_snapshot`/`spec_restore`; 2026-12-22; not upstream; fork issue #46) — opt-in with
  `EXO_MTP_OVERLAP=1`, set on both nodes; unset or `0` keeps the loop where the two pipeline stages take turns. The
  first stage starts the next step on the drafter's guessed tokens while the last stage still checks the current one. A
  right guess stands; a wrong one is undone whole and the real step runs. The drafter stays on the last stage. Eligible
  is what decodes speculatively on Qwen4 across two pipeline stages over MLX's ring; everything else (JACCL,
  logprobs, one node, a node without the switch) decodes as before. Kept tokens are the main model's own samples; the
  mix of 1, 2 and 3-row steps differs, and with it the rounding: without `EXO_ROW_EXACT` (next entry but one) greedy text
  can differ in wording.
  Launch line of our two-node cluster (the first four variables are the ones it had before):

  ```
  env MLX_SDPA_BLOCKS=1024 MLX_METAL_RESIDENCY_REFRESH_INTERVAL_MS=500 EXO_NGRAM_PACKED=1 EXO_MLX_MEMORY_LIMIT_GB=20 EXO_MTP_OVERLAP=1 ~/exo-current/bin/exo -v --no-fast-synch
  ```

  Measured on that cluster (2026-12-22, oQ4h, 512 tokens, one run per prompt and loop), decode tok/s against the loop
  without overlap: +11.6 % at 4k (6 prompts: code +16.2 %, prose +7.1 %), +11.7 % at 32k (2), +8.9 % at 128k (2),
  +12.4 % sampled at 4k (2), +2.6 % in Thai (2; within the noise, the drafter is rarely sure there). No prompt got
  slower. MLX peak at 128k: +0.1 GB between requests with the whole prompt cached; 18.4 GB at most. The main model's own
  first choice agrees with the text as often as without overlap (4k: 96.7 % against 96.1 %; 32k prose and Thai: 92.9 %
  against 93.6 %, one Thai answer 3 points lower). A follow-up turn after a finished and after a cancelled answer
  reused the prefix cache. Not tested live: thinking on, tool calls, many hours of use. Gated by
  `test_qwen4_exp_mtp_overlap.py` (two processes over the ring: every wrong guess undone bit for bit, a request ending
  anywhere, the next turn from the prefix cache, a lost peer, the switch).
- **Qwen4 oQh v2 (trellis) checkpoints** (`engines/mlx/trellis/`, `models/qwen4/trellis.py`, `qwen4_exp.py` `sanitize`,
  `loading.py`, `sharding.py`; 2026-12-11; ported from oMLX at jundot/omlx `5872dbca`, Apache-2.0, FITQ codes CC BY 4.0;
  not upstream) — a Qwen4 checkpoint whose config carries `omlx_oqh.version` 2 and whose matrices are stored as trellis
  codes (`tq_words`/`tq_rscale`/`tq_isign`/`tq_osign`: 16x16 tiles, code types t2-t6, block-Hadamard rotations on the
  input and output) loads with `trust_remote_code` false: `sanitize` swaps each matching linear for a `TrellisLinear`
  and each MoE block with trellis `switch_mlp.gate_up_proj`/`down_proj` for a `TrellisSparseMoeBlock`, and
  `build_trellis_kernels` compiles oMLX's JIT Metal kernels after load (dense gemv for up to 4 rows, chunked decode up to
  12, a GEMM for prefill; the fused MoE decode up to 64 rows and its prefill path). Any other `omlx_oqh` version is
  refused, oQh v1 and NAX/M5 kernels are not ported, and tensor parallel is refused for trellis checkpoints (pipeline
  only). Other checkpoints never reach this code. Gated by `test_trellis_kernels.py` (every code type and shape of
  `zviratko/Qwen4-35B-A3B-Uncensored-oQ4h-mtp` against oMLX's NumPy reference decode) and `test_qwen4_trellis.py`
  (a tiny trellis checkpoint through `load_model_checked` against its dense twin). Measured 2026-12-11 on the two-node
  cluster, that checkpoint (rev `248fa135`, card `local/qwen4-35b-a3b-uncensored-oq4h` with production's oQ8e n-gram
  table) against oQ4e, interleaved, both on this build with the since-reverted HC kernels on: decode tok/s -5 to +3 %,
  prefill -1.4 to -4.3 % (the trellis GEMM decodes codes inline), TTFT +1.4 to +4.4 %, MLX peak the same, quality 25/27
  on both, 0 errors in 154 requests. Since 2026-12-25 the MoE prefill GEMM reads experts in row tiles of 32 instead of 16
  once a chunk has at least 48 routed rows per expert (1,536 rows at 256 experts, top-8; `moe.gemm_rows`, after oMLX
  PR #6975 at `10fa79b9`): each tile decodes its expert's weights again, so this decodes them about half as often, with
  the same output bits (`test_trellis_kernels.py` `test_moe_wide_tiles_give_the_same_bits`). `EXO_MOE_WIDE_TILES=0`
  keeps tiles of 16. The speed-up is not measured on this cluster yet.
- **The same words with guess-ahead on or off, Qwen4 oQh v2** (`models/qwen4/row_exact.py`, `generator/draws.py`;
  2026-12-24; not upstream) — on by default for trellis checkpoints; `EXO_ROW_EXACT=0` on any node turns it off (the
  nodes agree at load). MLX multiplies a matrix by one row in one kernel and by two or three in another, and the last
  bits differ, so with MTP a near-tie could go to the other token. A single row is now sent twice and the first result
  kept, in the four kinds of layer that differ: the hyper-connection mixers, the GDN's `in_proj_a`/`in_proj_b`, the
  router and `lm_head`. The draws are keyed by seed and place in the reply, so rows thrown away no longer shift the
  random numbers of sampled replies; the text of a given seed is another one than before. Measured on the two M4 Macs
  on 2026-12-25: 29 requests at temperature 0 and 14 at temperature 1 with fixed seeds, up to a 32K chat with two
  follow-ups from the prefix cache, give the same text without MTP, with it and with `EXO_MTP_OVERLAP=1`; before, MTP
  changed both 512-token replies compared, and could change its own from run to run. Writing (tok/s, before → after,
  mean of two runs, overlap on): 4K code 45.9 → 45.7, 4K prose 34.7 → 34.3, 32K code 40.9 → 41.2, all within the spread
  between runs; without MTP 4K 25.8 → 24.9 and 32K 25.3 → 24.5 (-3.4%), as every step there has a single row. These
  numbers are from MLX 0.32.5. On 0.33.0, 43 of 43 requests gave the same text all three ways (2026-12-25). The QSA
  block search (`QSAIndexer._block_scores`) needs no change: on an M4 its product gives a row the same bits in up to 12 rows,
  which is a step of three tokens with 4 heads each; from 13 rows on they differ, so a step of four tokens would need one.
  Rests on MLX's choice of kernels: run `test_qwen4_row_exact.py` and `test_trellis_kernels.py` on an M4 after every MLX
  update.

### Expected test failures

`test_app_state_fixture.py` fails on this branch: our `ModelCard` carries `mtp`, `weightsRepo` and
`ngramTable`, which upstream's app-state fixture does not have. The wire-schema snapshot does carry them
(`WIRE_VERSION` 9; 9 added `tool_choice` and `parallel_tool_calls` to the request, so both Macs must be
updated together).
`test_event_ordering.py` can time out under full-suite load; it passes on its own.

## Upstream PRs merged before they land on `main`

Each one is a **merge commit of the PR head**, so upstream's SHAs stay in our history and a later merge of
`upstream/main` after the PR lands is a no-op for those files. Drop the row once upstream merges the PR.

| PR | Head | What it fixes for us |
|---|---|---|
| [exo#2611](https://github.com/exo-explore/exo/pull/2611) | `22144ec0` | Tool-call heartbeat. Upstream's stall watchdog (#2370, `RUNNER_STALL_TIMEOUT = 90 s`) kills a runner that sends nothing for 90 s. A tool call is held back until it is complete, so any tool call longer than ~90 s of decode (~3k tokens at 32k, ~1.85k at 128k) was killed mid-generation. Now the generator yields `HeldResponse` for each held-back token, and the runner sends `RunnerProgressed` at most every 5 s. That is a `RunnerEvent`, so it never goes on the wire or into the event log, and it refreshes the supervisor's last-heard time. The 90 s timeout is unchanged. It covers our MTP path too: `mtp_stream_generate` yields one response per committed token into the same loop. There is no cap on heartbeats, so a model looping inside a tool call runs to `max_tokens` instead of tripping the watchdog. Gated by `test_held_tool_call_progress.py` and `test_runner_supervisor.py` |
| [exo#2504](https://github.com/exo-explore/exo/pull/2504) | `d146317d` | Recovers malformed Qwen3-Coder (`qwen3_coder`, Ornith) tool calls. The strict mlx-lm parser returns `{}` silently for a missing `</parameter>`, `<parameter name="x">` or a JSON body (the client rejects the call, the template replays the empty call and the agent loops), raises on a missing `</function>`, folds the next parameter into an unclosed middle one, and cuts short a value that itself contains `</parameter>` (a wrong edit with no error). Now `ToolParser.parse` first splits the call on the requested tool's own parameter names when tools are present and `<function=` is in the text, then falls back to the strict parser, and `make_mlx_parser` adds a lenient regex fallback when the strict parse raises or yields no arguments. A call that would still reach the client as `{}` for a tool with `required` parameters is a parse failure instead (raw text returned). Conflicted with upstream's later `tool_parsers.py` changes; the merge keeps upstream's `_inner_parser(text, tools)` as the strict path and both sides' new helpers. Fork follow-up (`tool_parsers: type schema-path values like qwen3_coder…`): the PR's schema path returned every value as a string and folded parameters the schema doesn't name into their neighbour, which changed well-formed calls (object/array values, `null`, `3.0` for an integer); it now types values with a copy of qwen3_coder's `_convert_param_value` and treats an unknown `<parameter=…>` after a close tag (or first) as its own argument. Gated by the PR's additions to `test_parse_tool_calls.py`, our `TestQwenSchemaPathMatchesStrictTyping`, and a replay of 57 production tool calls (identical old vs new) |
| [exo#2503](https://github.com/exo-explore/exo/pull/2503) | `b0f22504` | A client cancel no longer tears down a healthy instance. `RunnerSupervisor._send_cancel` handed the task id to the runner with `send_async` under `move_on_after(0.5)`; a hand-off slower than 0.5 s (a busy event loop while streaming) logged `cancel pipe blocked` and stopped the live runner, so the model reloaded and in-flight requests failed. Now it uses `send_nowait` on the unbounded mp queue, and a `WouldBlock` sends in the background without touching the runner. The status `assert` for a `Complete` in `_forward_events` (a cancelled task can complete just as the runner reports Ready) is a logged warning; upstream's `stopping` exemption is kept. Conflicted with upstream's `supervisor.py` rewrite; the PR's tests are adapted to the new helpers. Gated by the PR's two tests in `test_runner_supervisor.py`, which fail on the old code |
| [exo#2523](https://github.com/exo-explore/exo/pull/2523) | `eb4d8c30` | Memory backpressure during prefill. `set_wired_limit_for_model` now also sets `mx.set_memory_limit(working set − 2 GiB)` (`MEMORY_LIMIT_MARGIN`; `Memory.from_gb` is binary). MLX's default limit is `min(1.5 × working set, 0.95 × RAM)`: on our nodes (`iogpu.wired_limit_mb=20480`, so a 20.0 GiB working set) that is 22.8 GiB, above the working set. The memory limit is the point where an eval waits for in-flight command buffers to retire before it encodes more, so a lazy prefill chunk can no longer queue intermediates past the working set and fail with `kIOGPUCommandBufferCallbackErrorOutOfMemory` (hit once on 2026-08-20 by back-to-back cold 128k requests). On our nodes the limit is 18.0 GiB. It never refuses an allocation, so it can slow a prefill near the limit but cannot fail one. The limit is per process and ignores cache classes, so it covers Qwen4's QSA caches and Ornith's caches alike. `EXO_MLX_MEMORY_LIMIT_GB` overrides it (GiB, or `0` for MLX's default, which is the A/B "off" switch). Composes with `limit_buffer_cache()`, which caps the freed-buffer pool instead. Log line at load: `MLX memory limit set to … (was …)`. Merged clean. Gated by `test_memory_limit.py` |
| [exo#2609](https://github.com/exo-explore/exo/pull/2609) | `8a3dff3c` | Qwen3.8-Flash-Next (`qwen4_exp`) vision: mlx-vlm has no `qwen4_exp`, so the vision config is aliased to `qwen3_5` (`mlx_vlm_model_type_aliases` in the family spec, `_alias_vision_model_type` in `vision.py`). Without it the encoder never loads and images are silently dropped. Prerequisite for Qwen4 MoE vision (below). Gated by `test_vision_model_type_alias.py` |
| [exo#2610](https://github.com/exo-explore/exo/pull/2610) | `4df6a34a` | `qwen4_exp` sliced prefill: long prompts run attention one query slice at a time so the scores fit (a 128k prefill otherwise does not). Gated by `test_qwen4_exp_sliced_prefill.py` |
| [exo#2608](https://github.com/exo-explore/exo/pull/2608) | `06d84177` | `qwen4_exp` MTP speculative decoding across the pipeline (`generator/mtp_speculative.py`, `qwen4_exp_mtp.py`, `scripts/convert_qwen4_exp_mtp.py`) and sparse decode attention (the indexer's keys, gathered). Conflicted with #2610 and with our per-card MTP: in `generate.py` the per-card MTP (Ornith) keeps priority, then this path, then plain decode; in `qwen4_exp.py` #2610's sliced prefill is ported onto this PR's indexer (`Attention._prefill` + `QSAIndexer.select_rows`). Off for logprob requests (and for image requests until 2026-12-24). Gated by `test_qwen4_exp_mtp.py` and `test_qwen4_exp_sparse_decode.py` |

## Taken from upstream on the 2026-11-26 merge

- **Subsumed:** the `ArraysCache.cache`-not-`.state` fixes (`11e14123`, `3e6a6498`, `7f90c930`). Upstream pins
  post-#1632 mlx-lm and fixed those sites in `engines/mlx/cache.py` and `disaggregated/adapter.py` itself; the merge took
  upstream's handling (`cache.py` still carries the two prefix-cache changes above). `impl_shard_downloader.py` is gone (upstream's download coordinator replaced it), so
  the `weights_repo` alias moved to `ModelCard.weights_card()` (above).
- **New behaviour worth knowing:** the model registry (`models/registry.py`) imports every model family at
  startup, which is why mlx-lm had to be merged up to upstream's rev rather than kept on the old base;
  DeepSeek V4 is vendored (`engines/mlx/models/deepseek_v4/`); placed deployments persist in
  `~/.exo/deployments.json` and come back after a restart; nodes announce a `build_id` and refuse peers
  with a different one, so **both nodes must run the same closure**; requests stream over HTTP from the
  node that runs them (#2597).
- Measured on 2× M4 (2026-11-26, 12 cold-launch invocations alternating builds, Ornith-1.5-35B-A3B 4-bit,
  512 output tokens), merged build vs the previous `5a1d5d15` build:

  | | prefill tok/s | decode tok/s |
  |---|---|---|
  | 32k, MTP card (4 runs each) | 507.2 → 529.7 (+4.4 %) | 36.71 → 37.20 (+1.3 %) |
  | 32k, plain card (4 runs each) | 508.3 → 529.5 (+4.2 %) | 29.38 → 30.88 (+5.1 %) |
  | 128k, MTP card (2 runs each) | 269.5 → 284.2 (+5.5 %) | 20.59 → 21.59 (+4.8 %) |

  Peak memory 12–15 MB lower; no OOM, stall or runner death.

## Dropped on the 2026-10-14 rebase (upstream already fixed them)

- `2bbbdc1c` custom cards adopted on cold start → upstream `e0cf3429` (#2336) re-announces saved cards
  every 10 s until the state has them, deletes a card only after it was seen and then removed, and fixes
  the origin-node wart (the node a card was added on now writes its own TOML).
- `37a3138e` "no announce left the host" warning → upstream `3445d6ad` (#2320), same macOS Local Network hint.
- `f609a765` core → upstream `75d8ad2b` (#2394); the remainder is kept as `137911e1` (above).
- `04409021` + `92400d09` packed GDN kernel added to exo, then moved into mlx-lm → net zero.
- `e961c4c6` mlx-vlm 0.4.4 nix patch → already removed by the mlx-vlm 0.7.4 bump.
- Merge commit `b20b4adc` → a rebase drops merges.

## Branches in this repository

| Ref | Role |
|---|---|
| `internal-use` | 🟢 live; default; what the cluster is built from |
| tag `backup/internal-use-e7e526f0` | `internal-use` before the Qwen4 MoE merge (2026-12-05; the deployed build's source) |
| tag `backup/internal-use-5a1d5d15` | `internal-use` before the 2026-11-26 upstream merge (the build it replaced) |
| tag `backup/internal-use-e1dcc398` | `internal-use` before exo#2434 |
| `internal-use-legacy` | the pre-rebase lineage, `14e2a2986fc8a92cae40005fdfaaa34d6158248b` (contains the fused-GDN-kernel head `d3db334b`); pairs with mlx-lm `internal-use-legacy`. Kept as a rollback source, not developed |
| `main` | mirror of the 2026-10-14 upstream fork point `bc412e22` |
| `fix/tool-call-truncation-not-error` | topic branch for `f609a765`; already cherry-picked onto `internal-use` |
| `feat/mtp-pipeline` | reference: the native MTP speculative-decoding implementation as developed (2026-10-04/05); fast-forwarded into `internal-use` once the per-card version passed its gates. Kept, not rewritten |

Anything else is new work or a keep-alive someone re-added. The matching mlx-lm fork has
`internal-use`, `backup/internal-use-60f738d9` (its pre-merge `leo/deepseek-v4` lineage),
`internal-use-legacy`, `leo/deepseek-v4` and `main`.

## Working in a checkout

**`app/EXO/uninstall-exo.sh` is deleted in the working tree of every cluster checkout, not in
this branch.** The expected `git status` is exactly

```
 D app/EXO/uninstall-exo.sh
```

The script `rm -rf`s `~/.exo` — the model weights and every model card — and destroys the
networking layer that the deleted EXO.app used to maintain. **Never run it.** Two build-procedure
consequences follow from it being a working-tree deletion:

- The flake builds the **dirty working tree**, so a `git reset --hard` (or `git checkout .`,
  `git stash pop`, …) restores the file and the node then produces a *different* store path from
  a node where it is still deleted. Both nodes must show the ` D` line before building; if they
  disagree, re-delete the file rather than trusting a green build.
- The flake also **excludes untracked files**. A new source file must be `git add`ed before
  `nix build`, or the closure silently omits it and every runner crashes at import — long after
  the build reported success.

Other things that bit us: `nix build` leaves a `./result` symlink that is an indirect GC root,
so delete it after each build or retired closures never get collected; `nix build` on its own
does **not** run the type gate — `nix build .#checks.aarch64-darwin.typecheck` does, and it is a
real pass/fail (`0 errors` expected); `$?` after `nix build … | tail` is `tail`'s exit code.

## Deployed state

Stamped 2026-11-26 (upstream merge). This section goes stale first; the cluster's operator notes are
the source of truth for anything operational.

| | |
|---|---|
| Running closure | built from this branch's head (the merge of upstream `a60b9569`), independently on both nodes to the same store path. Store paths live in the operator notes, not here: this file is flake source, so naming a hash here would change it |
| One-step rollback | `~/exo-rollback-0pwl4ryv` → the build from `5a1d5d15` (tag `backup/internal-use-5a1d5d15`); next back `~/exo-rollback-prf6kjvg` → `e1dcc398`. `~/exo-rollback-*`, `~/exo-prev` and `~/exo-archive-*` roots hold the older builds |
| Launch variables | see "Overlapped Qwen4 MTP decode" above for the full line; `EXO_MTP_OVERLAP=1` must be set on both nodes |
| Deploy step | re-point the `~/exo-current` GC root and restart the `exo` tmux session on both nodes; the supervisor resolves the binary through that symlink. Roll back both nodes together: the `build_id` gate keeps mixed builds apart |

## Installing / building

```sh
uv sync --extra mlx                                  # checkout venv (single-process work only)
nix build                                            # darwin closure
nix build .#checks.aarch64-darwin.typecheck          # the type gate
```

A checkout venv can run one process and the unit tests, but two checkout-venv nodes do **not**
peer with each other — every end-to-end cluster test needs a `nix build` + GC-root deploy.
Everything in the [upstream README](./README.md) otherwise applies.
