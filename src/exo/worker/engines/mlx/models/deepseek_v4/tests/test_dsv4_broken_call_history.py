"""Arguments in the conversation that aren't a JSON object must not fail the request."""

import pytest

from exo.worker.engines.mlx.models.deepseek_v4.encoding import encode_arguments_to_dsml


@pytest.mark.parametrize("arguments", ['{"city": "Os', "[1, 2]", "5", '"Oslo"'])
def test_broken_arguments_reach_the_model_as_written(arguments: str):
    encoded = encode_arguments_to_dsml({"name": "weather", "arguments": arguments})

    assert 'name="arguments" string="true"' in encoded
    assert f">{arguments}<" in encoded
