import torch
from torch import nn


class BiLSTMTransformerModel(nn.Module):
    """BiLSTM + Transformer Encoder model for expected-return prediction.

    The model keeps every tensor in batch-first format:
    - input: (batch, sequence_length, feature_count)
    - BiLSTM output: (batch, sequence_length, hidden_size * 2)
    - Transformer output: (batch, sequence_length, hidden_size * 2)
    - prediction: (batch,)
    """

    def __init__(
        self,
        input_size: int = 1,
        hidden_size: int = 64,
        num_layers: int = 1,
        nhead: int = 4,
        num_encoder_layers: int = 2,
        dropout: float = 0.1,
        dim_feedforward: int = 128,
    ) -> None:
        super().__init__()
        d_model = hidden_size * 2
        if d_model % nhead != 0:
            raise ValueError(
                "BiLSTM Transformer dimension mismatch: "
                f"hidden_size * 2 = {d_model} must be divisible by nhead = {nhead}."
            )

        recurrent_dropout = dropout if num_layers > 1 else 0.0
        self.bilstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=recurrent_dropout,
            batch_first=True,
            bidirectional=True,
        )
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
            activation="gelu",
        )
        self.transformer = nn.TransformerEncoder(
            encoder_layer=encoder_layer,
            num_layers=num_encoder_layers,
        )
        self.norm = nn.LayerNorm(d_model)
        self.output = nn.Linear(d_model, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        sequence_output, _ = self.bilstm(x)
        transformer_output = self.transformer(sequence_output)
        last_step = self.norm(transformer_output[:, -1, :])
        return self.output(last_step).squeeze(-1)

