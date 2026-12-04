"""Write a row-interleaved copy of a qwen4_exp / qwen4_moe model's n-gram tables (one per
PLE layer) to ~/.exo/ngram/<model dir>/, which exo reads instead of the checkpoint's
separate weight/scales/biases tensors when EXO_NGRAM_PACKED=1.

    uv run python scripts/pack_ngram_table.py ~/.exo/models/mlx-community--Qwen4-35B-A3B-4bit
"""

import argparse
import json
import os
import time
from pathlib import Path
from typing import cast

import numpy as np

from exo.worker.engines.mlx.models.qwen3.qwen4_exp import (
    _SHARD_KEY,  # pyright: ignore[reportPrivateUsage]
    NGramHasher,
    NGramTable,
    TextArgs,
    packed_table_path,
    write_packed_table,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument("model", type=Path, help="exo model directory")
    model_dir = cast(Path, parser.parse_args().model).expanduser()
    os.environ["EXO_NGRAM_PACKED"] = "0"  # read the checkpoint's own tensors
    config = cast(
        dict[str, object], json.loads((model_dir / "config.json").read_text())
    )
    text = cast(dict[str, object], config.get("text_config", config))
    args = TextArgs.from_dict(text)
    width = args.ple_dim // NGramHasher(args, 0).ngram_heads
    weight_map = cast(
        dict[str, str],
        json.loads((model_dir / "model.safetensors.index.json").read_text())[
            "weight_map"
        ],
    )
    prefixes = sorted(
        {
            match["prefix"]
            for key in weight_map
            if (match := _SHARD_KEY.match(key)) is not None
            and not key.startswith("mtp.")
        }
    )
    for prefix in prefixes:
        table = NGramTable(model_dir, prefix, width)
        out = packed_table_path(model_dir, prefix)
        began = time.time()
        write_packed_table(table, out)
        os.environ["EXO_NGRAM_PACKED"] = "1"
        packed = NGramTable(model_dir, prefix, width)
        os.environ["EXO_NGRAM_PACKED"] = "0"
        sample = np.unique(
            np.random.default_rng(0).integers(0, table.rows, size=200_000)
        ).astype(np.int64)
        sample[0], sample[-1] = 0, table.rows - 1
        for a, b in zip(table.read_raw(sample), packed.read_raw(sample), strict=True):
            if not np.array_equal(a, b):
                raise SystemExit(f"{out}: the packed rows differ from the source")
        print(
            f"{prefix}: {table.rows} rows x {table.row_bytes} B -> {out} "
            f"({out.stat().st_size / 1e9:.2f} GB, {time.time() - began:.0f} s, "
            f"{len(sample)} sampled rows identical)"
        )


if __name__ == "__main__":
    main()
