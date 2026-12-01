import torch
from torch import nn

class TransformerEncoder(nn.Module):
    #Transformer encoder layers, same input and output shape
    def __init__(self, input_size: int, num_heads: int = 1, num_layers: int = 1) -> None:
        super().__init__()
        self.layers = nn.ModuleList([
            nn.TransformerEncoderLayer(d_model=input_size, nhead=num_heads, batch_first=False) 
            for _ in range(num_layers)
        ])

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        output = inputs
        for layer in self.layers:
            output = layer(output)
        return output
