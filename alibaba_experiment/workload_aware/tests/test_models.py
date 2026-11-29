import numpy as np
import pytest
import torch

from wa.data.scaling import DeltaScaler
from wa.models.baselines import GRUMulti, PaperRNN, naive_predict
from wa.train.trainer import masked_mse, reconstruct_delta


def test_naive_predict_shape_and_value():
    y = np.arange(2 * 10 * 2, dtype=float).reshape(2, 10, 2)
    origins = np.array([3, 5, 7])
    out = naive_predict(y, origins, 3)
    assert out.shape == (3, 2, 3, 2)
    assert np.allclose(out[1, 0, :, 0], y[0, 5, 0])
    assert np.allclose(out[2, 1, 2, 1], y[1, 7, 1])


@pytest.mark.parametrize("cell", ["rnn", "lstm"])
def test_paper_rnn_shape(cell):
    m = PaperRNN(cell, hidden=8, n_out=3)
    assert m(torch.randn(5, 12)).shape == (5, 3)
    kind = torch.nn.RNN if cell == "rnn" else torch.nn.LSTM
    assert isinstance(m.rnn, kind)


def test_paper_rnn_bad_cell():
    with pytest.raises(ValueError):
        PaperRNN("gru")


def test_gru_multi_shape():
    m = GRUMulti(in_dim=7, hidden=8, n_h=3)
    assert m(torch.randn(4, 12, 7)).shape == (4, 3, 2)


def test_masked_mse_value():
    pred = torch.zeros(4, 3, 2)
    target = torch.ones(4, 3, 2)
    assert masked_mse(pred, target, torch.ones(4, 3)).item() == pytest.approx(1.0)
    half = torch.zeros(4, 3)
    half[:2] = 1.0
    assert masked_mse(pred, target, half).item() == pytest.approx(1.0)


def test_mask_both_ends():
    pred = torch.randn(4, 3, 2, requires_grad=True)
    target = torch.randn(4, 3, 2)
    valid = torch.ones(4, 3)
    valid[1, :] = 0.0
    valid[2, 1] = 0.0
    base = masked_mse(pred, target, valid)
    t2 = target.clone()
    t2[1] = 1e6
    t2[2, 1] = float("nan")
    p2 = pred.detach().clone()
    p2[1] = float("inf")
    p2.requires_grad_(True)
    loss = masked_mse(p2, t2, valid)
    assert torch.isfinite(loss)
    assert loss.item() == pytest.approx(base.item())
    loss.backward()
    assert torch.isfinite(p2.grad).all()
    assert (p2.grad[1] == 0).all()


def test_masked_mse_all_invalid_has_grad():
    pred = torch.randn(2, 3, 2, requires_grad=True)
    loss = masked_mse(pred, torch.full((2, 3, 2), 1e6), torch.zeros(2, 3))
    assert loss.item() == 0.0
    loss.backward()
    assert pred.grad is not None and torch.isfinite(pred.grad).all()


def test_reconstruct():
    sc = DeltaScaler()
    sc.mu = np.array([[1.0, 1.0]])
    sc.sigma = np.array([[2.0, 2.0]])
    sc.eps = 0.0
    y_k = np.full((1, 1, 2), 40.0)
    assert np.allclose(reconstruct_delta(y_k, np.ones((1, 1, 2)), sc), 43.0)
    assert np.allclose(reconstruct_delta(y_k, np.full((1, 1, 2), 100.0), sc), 100.0)
    assert np.allclose(reconstruct_delta(y_k, np.full((1, 1, 2), -100.0), sc), 0.0)
