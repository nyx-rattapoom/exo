"""Random draws keyed by the request's seed and the token's place in the reply.

MLX draws from one stream: each draw moves it on. Guess-ahead draws once per row it checks,
also for rows it then throws away, so after the first wrong guess every later token would be
drawn with other random numbers than without guess-ahead. With a key per place the token at
a place always gets the same numbers, however the steps were cut."""

import hashlib
import itertools
from collections.abc import Callable

import mlx.core as mx

Sampler = Callable[[mx.array], mx.array]
# Called with a token's place in the reply (from 0) before the token is drawn
PlaceDraw = Callable[[int], None]


def draw_seed(seed: int, place: int) -> int:
    """64 bits from the two together, so that seed 1's second token doesn't share its
    numbers with seed 2's first."""
    digest = hashlib.blake2b(f"{seed}:{place}".encode(), digest_size=8).digest()
    return int.from_bytes(digest, "big")


def draws_by_place(seed: int) -> PlaceDraw:
    def place_draw(place: int) -> None:
        mx.random.seed(draw_seed(seed, place))

    return place_draw


def in_order(sampler: Sampler, place_draw: PlaceDraw) -> Sampler:
    """``sampler`` for a loop that draws the reply's tokens one after the other, each once."""
    places = itertools.count()

    def sample(logprobs: mx.array) -> mx.array:
        place_draw(next(places))
        return sampler(logprobs)

    return sample
