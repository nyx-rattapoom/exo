"""Environment knobs for the DFlash trial (no model-card field yet).

EXO_DFLASH_DRAFT   directory with the draft's config.json + *.safetensors
                   (e.g. z-lab/Qwen3.6-35B-A3B-DFlash). Unset = DFlash off.
EXO_DFLASH_BLOCK   verify width T = anchor + T-1 drafts (default 8).
EXO_DFLASH_WINDOW  context positions kept per draft layer (default 4096 =
                   the draft's trained sliding window).
EXO_DFLASH_SINK    leading positions the full-attention draft layer keeps
                   besides the window (default 64).
EXO_DFLASH_BITS    draft weight quantisation: 4 (default), 8 or 0 (bf16).
EXO_DFLASH_LOG_EVERY  log stats every N rounds (0 = only per request).
"""

import os
from dataclasses import dataclass
from pathlib import Path


def _int_env(name: str, default: int) -> int:
    raw = os.environ.get(name, "").strip()
    if raw == "":
        return default
    try:
        return int(raw)
    except ValueError as e:
        raise ValueError(f"{name} must be an integer, got {raw!r}") from e


@dataclass(frozen=True)
class DflashSettings:
    draft_dir: Path
    block: int
    window: int
    sink: int
    bits: int
    log_every: int


def dflash_settings() -> DflashSettings | None:
    """Read live (tests monkeypatch the environment)."""
    raw = os.environ.get("EXO_DFLASH_DRAFT", "").strip()
    if not raw:
        return None
    s = DflashSettings(
        draft_dir=Path(raw).expanduser(),
        block=_int_env("EXO_DFLASH_BLOCK", 8),
        window=_int_env("EXO_DFLASH_WINDOW", 4096),
        sink=_int_env("EXO_DFLASH_SINK", 64),
        bits=_int_env("EXO_DFLASH_BITS", 4),
        log_every=_int_env("EXO_DFLASH_LOG_EVERY", 0),
    )
    if s.block < 2:
        raise ValueError(f"EXO_DFLASH_BLOCK must be >= 2, got {s.block}")
    if s.window < 1 or s.sink < 0:
        raise ValueError("EXO_DFLASH_WINDOW must be >= 1 and EXO_DFLASH_SINK >= 0")
    if s.bits not in (0, 4, 8):
        raise ValueError(f"EXO_DFLASH_BITS must be 0, 4 or 8, got {s.bits}")
    return s
