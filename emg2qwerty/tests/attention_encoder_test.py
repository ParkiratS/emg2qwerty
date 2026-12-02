from functools import partial

import pytest
import torch

from emg2qwerty.encoders.conformer import ConformerEncoder
from emg2qwerty.encoders.transformer import TransformerEncoder


@pytest.mark.parametrize(
    "encoder_type", (TransformerEncoder, partial(ConformerEncoder, filters=12))
)
def test_attention_receives_positions_and_masks_padding(encoder_type):
    torch.manual_seed(0)
    legacy = encoder_type(input_size=24).eval()
    positioned = encoder_type(input_size=24, use_positional_encoding=True).eval()
    positioned.load_state_dict(legacy.state_dict(), strict=True)

    inputs = torch.randn(1, 2, 24).repeat(12, 1, 1)
    lengths = torch.tensor([12, 8])
    padded = inputs.clone()
    padded[8:, 1] = 50

    with torch.inference_mode():
        old = legacy(inputs, lengths)
        fixed = positioned(inputs, lengths)
        fixed_padded = positioned(padded, lengths)

    # Identical interior frames (and their convolution neighborhoods) get positions.
    torch.testing.assert_close(old[2], old[5])
    assert not torch.allclose(fixed[2], fixed[5])
    assert fixed.shape == inputs.shape
    torch.testing.assert_close(fixed[:8], fixed_padded[:8])
