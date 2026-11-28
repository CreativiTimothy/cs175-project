import torch
from torch import nn


class MultiTimeframeModel(nn.Module):
    """Comparable FNN, RNN, GRU, and LSTM models using both sequence and timeframe summaries."""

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
        self.register_buffer("direct_indices", torch.tensor(direct_indices, dtype=torch.long))

        context_in = timeframe_count * feature_count + timeframe_count
        self.context = nn.Sequential(
            nn.Linear(context_in, context_hidden),
            nn.LayerNorm(context_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(context_hidden, 64),
            nn.LayerNorm(64),
            nn.GELU(),
            nn.Dropout(dropout),
        )

        if model_type == "fnn":
            self.seq_encoder = nn.Sequential(
                nn.Linear(len(direct_indices) * 3, hidden_size),
                nn.LayerNorm(hidden_size),
                nn.GELU(),
                nn.Dropout(dropout),
            )
            fusion_input = hidden_size + 64
        else:
            self.projection = nn.Sequential(
                nn.Linear(len(direct_indices), projection_size),
                nn.LayerNorm(projection_size),
                nn.GELU(),
                nn.Dropout(dropout),
            )
            recurrent = {"rnn": nn.RNN, "gru": nn.GRU, "lstm": nn.LSTM}[model_type]
            kwargs = dict(input_size=projection_size, hidden_size=hidden_size, batch_first=True)
            if model_type == "rnn":
                kwargs["nonlinearity"] = "tanh"
            self.recurrent = recurrent(**kwargs)
            fusion_input = hidden_size + 64

        self.output = nn.Sequential(
            nn.Linear(fusion_input, fusion_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(fusion_hidden, 1),
        )

    def forward(self, target_sequence, summaries, context_mask=None):
        flat_summaries = summaries.flatten(start_dim=1)
        if context_mask is None:
            context_mask = torch.ones(
                summaries.shape[0], summaries.shape[1], device=summaries.device, dtype=summaries.dtype
            )
        context = self.context(torch.cat([flat_summaries, context_mask], dim=1))
        direct = torch.index_select(target_sequence, 2, self.direct_indices)

        if self.model_type == "fnn":
            seq_stats = torch.cat(
                [direct[:, -1, :], direct.mean(dim=1), direct.std(dim=1, unbiased=False)],
                dim=1,
            )
            seq_repr = self.seq_encoder(seq_stats)
        else:
            sequence, _ = self.recurrent(self.projection(direct))
            seq_repr = sequence[:, -1, :]

        combined = torch.cat([seq_repr, context], dim=1)
        return self.output(combined).squeeze(-1)
