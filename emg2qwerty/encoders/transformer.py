import torch
from torch import nn


class TransformerEncoder(nn.Module):
    """A time-first Transformer encoder that preserves the input shape."""

    def __init__(self, input_size: int, num_heads: int = 1, num_layers: int = 1) -> None:
        super().__init__()
        self.layers = nn.ModuleList(
            [nn.TransformerEncoderLayer(d_model=input_size, nhead=num_heads, batch_first=False)
                for _ in range(num_layers)]
        )

    def forward(self, inputs: torch.Tensor, input_lengths: torch.Tensor | None = None) -> torch.Tensor:
        padding_mask = None
        if input_lengths is not None:
            frame_indices = torch.arange(inputs.shape[0], device=inputs.device)
            padding_mask = frame_indices >= input_lengths.to(inputs.device)[:, None]

        output = inputs
        for layer in self.layers:
            output = layer(output, src_key_padding_mask=padding_mask)
        return output
