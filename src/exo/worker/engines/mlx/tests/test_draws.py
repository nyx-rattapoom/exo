"""A token's random numbers depend on the request's seed and the token's place only."""

import mlx.core as mx
from mlx_lm.sample_utils import make_sampler

from exo.worker.engines.mlx.generator.draws import (
    draw_seed,
    draws_by_place,
    in_order,
)

LOGPROBS = mx.log(mx.ones((1, 1000)) / 1000)


def test_seed_and_place_both_count() -> None:
    pairs = [(seed, place) for seed in range(40) for place in range(40)]
    seeds = {draw_seed(seed, place) for seed, place in pairs}
    assert len(seeds) == len(pairs)
    assert all(0 <= value < 1 << 64 for value in seeds)
    # Seeds as clients send them
    for seed in (-1, 0, (1 << 63) - 1):
        draws_by_place(seed)(0)


def test_draws_thrown_away_leave_the_next_ones_alone() -> None:
    sampler = make_sampler(temp=1.0)
    one_by_one = in_order(sampler, draws_by_place(7))
    plain = [int(one_by_one(LOGPROBS).item()) for _ in range(12)]
    assert len(set(plain)) > 6
    place_draw = draws_by_place(7)
    drawn: list[int] = []
    while len(drawn) < len(plain):
        # Three rows a step, the last one's draw is thrown away
        rows: list[mx.array] = []
        for i in range(3):
            place_draw(len(drawn) + i)
            rows.append(sampler(LOGPROBS))
        drawn += [int(row.item()) for row in rows[:2]]
    assert drawn == plain
