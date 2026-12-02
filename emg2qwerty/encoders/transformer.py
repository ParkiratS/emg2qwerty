import math

import torch
from torch import nn


class SinusoidalPositionEncoding(nn.Module):
    """Add deterministic frame positions to a time-first feature tensor."""

    def __init__(self, num_features: int) -> None:
        super().__init__()
        frequencies = torch.exp(
            torch.arange(0, num_features, 2) * (-math.log(10000.0) / num_features)
        )
        self.register_buffer("frequencies", frequencies, persistent=False)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        positions = torch.arange(
            inputs.shape[0], dtype=torch.float32, device=inputs.device
        )
        angles = positions[:, None] * self.frequencies.float()
        encoding = torch.stack((angles.sin(), angles.cos()), dim=-1).flatten(1)
        encoding = encoding[:, None, : inputs.shape[-1]]
        return inputs + encoding.to(dtype=inputs.dtype)


class TransformerEncoder(nn.Module):
    """A time-first Transformer encoder that preserves the input shape."""

    def __init__(
        self,
        input_size: int,
        num_heads: int = 1,
        num_layers: int = 1,
        use_positional_encoding: bool = False,
    ) -> None:
        super().__init__()
        self.position_encoding = (
            SinusoidalPositionEncoding(input_size)
            if use_positional_encoding
            else nn.Identity()
        )
        self.layers = nn.ModuleList(
            [
                nn.TransformerEncoderLayer(
                    d_model=input_size, nhead=num_heads, batch_first=False
                )
                for _ in range(num_layers)
            ]
        )

    def forward(
        self, inputs: torch.Tensor, input_lengths: torch.Tensor | None = None
    ) -> torch.Tensor:
        padding_mask = None
        if input_lengths is not None:
            frame_indices = torch.arange(inputs.shape[0], device=inputs.device)
            padding_mask = frame_indices >= input_lengths.to(inputs.device)[:, None]

        output = self.position_encoding(inputs)
        for layer in self.layers:
            output = layer(output, src_key_padding_mask=padding_mask)
        return output
