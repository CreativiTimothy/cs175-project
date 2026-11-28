import torch
from torch import nn


class V5MultiTimeframeModel(nn.Module):
    """Comparable FNN/RNN/GRU/LSTM encoders for the V5 stock ranker."""

    def __init__(
        self,
        model_type,
        feature_count,
        timeframe_count,
        direct_indices,
        projection_size=16,
        hidden_size=32,
        context_hidden=128,
        fusion_hidden=32,
        dropout=0.30,
    ):
        super().__init__()
        if model_type not in {"fnn", "rnn", "gru", "lstm"}:
            raise ValueError("model.type must be fnn, rnn, gru, or lstm")
        self.model_type = model_type
        self.register_buffer(
            "direct_indices", torch.tensor(direct_indices, dtype=torch.long)
        )
        self.context_encoder = nn.Sequential(
            nn.Linear(timeframe_count * feature_count, context_hidden),
            nn.LayerNorm(context_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(context_hidden, 64),
            nn.GELU(),
            nn.Dropout(dropout),
        )

        if model_type == "fnn":
            fusion_input = 64
        else:
            self.sequence_projection = nn.Sequential(
                nn.Linear(len(direct_indices), projection_size),
                nn.LayerNorm(projection_size),
                nn.GELU(),
                nn.Dropout(dropout),
            )
            recurrent_class = {
                "rnn": nn.RNN,
                "gru": nn.GRU,
                "lstm": nn.LSTM,
            }[model_type]
            kwargs = dict(
                input_size=projection_size,
                hidden_size=hidden_size,
                num_layers=1,
                batch_first=True,
            )
            if model_type == "rnn":
                kwargs["nonlinearity"] = "tanh"
            self.recurrent = recurrent_class(**kwargs)
            fusion_input = hidden_size + 64

        self.output = nn.Sequential(
            nn.Linear(fusion_input, fusion_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(fusion_hidden, 1),
        )

    def forward(self, target_sequence, timeframe_summaries):
        context = self.context_encoder(timeframe_summaries.flatten(start_dim=1))
        if self.model_type == "fnn":
            combined = context
        else:
            direct = torch.index_select(
                target_sequence, dim=2, index=self.direct_indices
            )
            sequence, _ = self.recurrent(self.sequence_projection(direct))
            combined = torch.cat([sequence[:, -1, :], context], dim=1)
        return self.output(combined).squeeze(-1)
