import torch

from src.models.fnn import FeedForwardNetwork
from src.models.lstm import LSTMNetwork
from src.models.multitimeframe import MultiTimeframeModel


def test_flattened_fnn_output_shape():
    model = FeedForwardNetwork(100, 96, [32, 16], 0.1, "flatten_sequence")
    assert model(torch.zeros(8, 100, 96)).shape == (8,)


def test_summary_fnn_uses_96_inputs():
    model = FeedForwardNetwork(100, 96, [64, 32], 0.3, "latest_summary")
    assert model.network[0].in_features == 96
    assert model(torch.zeros(8, 100, 96)).shape == (8,)


def test_lstm_output_shape_and_projection():
    model = LSTMNetwork(96, 32, 1, 0.3, projection_size=24)
    assert model.input_projection[0].in_features == 96
    assert model.input_projection[0].out_features == 24
    assert model(torch.zeros(8, 100, 96)).shape == (8,)


def test_multitimeframe_models_handle_masks():
    for model_type in ("fnn", "rnn", "gru", "lstm"):
        model = MultiTimeframeModel(model_type, feature_count=115, timeframe_count=2, direct_indices=list(range(15)))
        seq = torch.zeros(4, 100, 115)
        ctx = torch.zeros(4, 2, 115)
        mask = torch.tensor([[1.0, 1.0]] * 4)
        out = model(seq, ctx, mask)
        assert out.shape == (4,)
