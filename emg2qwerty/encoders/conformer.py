import torch
from torch import nn

from emg2qwerty.encoders.transformer import SinusoidalPositionEncoding


class CustomConvolution(nn.Module):
    def __init__(self, input_size: int, filters: int, kernel_size: int) -> None:
        super().__init__()
        self.convolution = nn.Conv1d(input_size, filters, kernel_size, padding="same")

    def forward(
        self, batch: tuple[torch.Tensor, torch.Tensor | None]
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        features, padding_mask = batch
        features = self.convolution(features.permute(1, 2, 0))
        return features.permute(2, 0, 1), padding_mask


class TransformerStack(nn.Module):
    def __init__(
        self,
        filters: int,
        num_heads: int,
        num_layers: int,
        use_positional_encoding: bool = False,
    ) -> None:
        super().__init__()
        self.position_encoding = (
            SinusoidalPositionEncoding(filters)
            if use_positional_encoding
            else nn.Identity()
        )
        layer = nn.TransformerEncoderLayer(
            d_model=filters,
            nhead=num_heads,
            dim_feedforward=4 * filters,
            batch_first=False,
        )
        self.transformer = nn.TransformerEncoder(
            layer, num_layers=num_layers, enable_nested_tensor=False
        )

    def forward(self, batch: tuple[torch.Tensor, torch.Tensor | None]) -> torch.Tensor:
        features, padding_mask = batch
        return self.transformer(
            self.position_encoding(features), src_key_padding_mask=padding_mask
        )


class ConformerEncoder(nn.Module):
    def __init__(
        self,
        input_size: int,
        num_heads: int = 1,
        num_layers: int = 1,
        filters: int = 128,
        kernel_size: int = 3,
        use_positional_encoding: bool = False,
    ) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            CustomConvolution(input_size, filters, kernel_size),
            TransformerStack(filters, num_heads, num_layers, use_positional_encoding),
            nn.Linear(filters, input_size),
        )

    def forward(
        self, inputs: torch.Tensor, input_lengths: torch.Tensor | None = None
    ) -> torch.Tensor:
        padding_mask = None
        if input_lengths is not None:
            frame_indices = torch.arange(inputs.shape[0], device=inputs.device)
            padding_mask = frame_indices >= input_lengths.to(inputs.device)[:, None]
            inputs = inputs.masked_fill(padding_mask.T.unsqueeze(-1), 0)

        outputs = self.layers((inputs, padding_mask))
        if padding_mask is not None:
            outputs = outputs.masked_fill(padding_mask.T.unsqueeze(-1), 0)
        return outputs
