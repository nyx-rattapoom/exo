from typing import final

from exo.shared.types.worker.runner_response import GenerationResponse


@final
class StopSequences:
    """Ends a reply before the first stop sequence it completes.

    Responses whose text may be the start of a stop sequence are held back until that is
    decided. They are held whole and never merged: the output parsers recognise tags by
    token, and log probabilities and reasoning tokens are counted per response."""

    def __init__(self, stop: str | list[str] | None) -> None:
        self._sequences = [stop] if isinstance(stop, str) else stop or []
        self._longest = max(map(len, self._sequences), default=0)
        self._held: list[GenerationResponse] = []
        self._text = ""
        self._cut_at: int | None = None

    def completed_by(self, text: str) -> bool:
        """Whether the reply's next text completes a stop sequence. Call `release` with
        the response for that text afterwards."""
        if not self._sequences:
            return False
        self._text += text
        matches = [
            (start + len(sequence), start)
            for sequence in self._sequences
            if (start := self._text.find(sequence)) >= 0
        ]
        if not matches:
            return False
        # The one that is complete first, so that the split into tokens doesn't matter
        _, self._cut_at = min(matches)
        return True

    def release(self, response: GenerationResponse) -> list[GenerationResponse]:
        """The responses that can go out now, in order."""
        if not self._sequences:
            return [response]
        self._held.append(response)
        if self._cut_at is not None:
            return self._cut(self._cut_at)
        if response.finish_reason is not None:
            return self._held

        undecided_from = self._undecided_from()
        count = end = 0
        for held in self._held:
            if end + len(held.text) > undecided_from:
                break
            end += len(held.text)
            count += 1
        ready, self._held = self._held[:count], self._held[count:]
        self._text = self._text[end:]
        return ready

    def _undecided_from(self) -> int:
        """Where the longest ending that could still become a stop sequence starts"""
        length = len(self._text)
        for start in range(max(0, length - self._longest + 1), length):
            ending = self._text[start:]
            if any(sequence.startswith(ending) for sequence in self._sequences):
                return start
        return length

    def _cut(self, cut_at: int) -> list[GenerationResponse]:
        responses: list[GenerationResponse] = []
        for held in self._held:
            text = held.text[: max(cut_at, 0)]
            cut_at -= len(held.text)
            responses.append(held.model_copy(update={"text": text}))
        return responses
