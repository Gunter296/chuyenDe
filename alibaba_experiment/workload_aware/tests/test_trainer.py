import logging

import pytest
import torch

from wa.config import load_config
from wa.stop import StopRequested
from wa.train.trainer import masked_mse, set_seed, train_loop


def _setup(seed_data=0):
    g = torch.Generator().manual_seed(seed_data)
    x = torch.randn(32, 5, generator=g)
    y = torch.randn(32, 3, 2, generator=g)
    valid = torch.ones(32, 3)
    return x, y, valid


class _Net(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = torch.nn.Linear(5, 6)

    def forward(self, x):
        return self.fc(x).view(-1, 3, 2)


def _run(tmp_path, seed, cfg, val_fn=None):
    x, y, valid = _setup()
    set_seed(seed)  # seed trước khi dựng model, để init phụ thuộc seed
    net = _Net()

    def it():
        for i in range(0, 32, 8):
            yield masked_mse(net(x[i : i + 8]), y[i : i + 8], valid[i : i + 8])

    def val(m):
        with torch.no_grad():
            return float((m(x) - y).abs().mean())

    hist = train_loop(net, it, val_fn or val, cfg, seed, tmp_path / f"c{seed}.pt", "cpu")
    return net, hist


def _cfg(**kw):
    cfg = load_config()
    cfg["train"].update(kw)
    return cfg


def test_seed_reproducible(tmp_path):
    cfg = _cfg(max_epochs=3)
    n1, h1 = _run(tmp_path, 1, cfg)
    n2, h2 = _run(tmp_path, 1, cfg)
    assert h1["train_loss"] == h2["train_loss"]
    assert torch.equal(n1.fc.weight, n2.fc.weight)


def test_seed_changes_init():
    set_seed(0)
    a = _Net()
    set_seed(1)
    b = _Net()
    set_seed(0)
    c = _Net()
    assert not torch.equal(a.fc.weight, b.fc.weight)
    assert torch.equal(a.fc.weight, c.fc.weight)


def test_best_weights_restored(tmp_path):
    cfg = _cfg(patience=2, max_epochs=10)
    vals = iter([3.0, 1.0, 2.0, 2.0, 2.0, 2.0])
    net, h = _run(tmp_path, 0, cfg, val_fn=lambda m: next(vals))
    best = torch.load(tmp_path / "c0.pt", map_location="cpu")
    assert h["best_epoch"] == 1 and h["stopped_epoch"] == 3
    assert torch.equal(net.fc.weight, best["fc.weight"])


def test_early_stopping(tmp_path):
    cfg = _cfg(patience=4, max_epochs=100)
    _, h = _run(tmp_path, 0, cfg, val_fn=lambda m: 1.0)
    assert len(h["val_mae"]) == 4 + 1
    assert h["best_epoch"] == 0
    assert (tmp_path / "c0.pt").is_file()


def test_checkpoint_is_best(tmp_path):
    cfg = _cfg(patience=2, max_epochs=10)
    vals = iter([3.0, 1.0, 2.0, 2.0, 2.0, 2.0])
    net, h = _run(tmp_path, 0, cfg, val_fn=lambda m: next(vals))
    assert h["best_epoch"] == 1 and h["best_val_mae"] == 1.0
    assert h["stopped_epoch"] == 3
    assert "fc.weight" in torch.load(tmp_path / "c0.pt", map_location="cpu")


# ------------------------------------------------------------------ checkpoint / resume (Spec §5.2)


class _Stop:
    """Giả `StopCondition`: `should_stop` trả True từ lần gọi thứ `after`."""

    def __init__(self, after):
        self.after, self.calls = after, 0

    def should_stop(self):
        self.calls += 1
        return self.calls >= self.after


def _run_resumable(tmp_path, seed, cfg, state_path=None, stop=None, on_epoch=None):
    """Như `_run` nhưng thứ tự batch lấy từ RNG toàn cục (để RNG phải được khôi phục khi resume)."""
    x, y, valid = _setup()
    set_seed(seed)
    net = _Net()

    def it():
        for i in torch.randperm(4).tolist():
            sl = slice(i * 8, i * 8 + 8)
            yield masked_mse(net(x[sl]), y[sl], valid[sl])

    def val(m):
        with torch.no_grad():
            return float((m(x) - y).abs().mean())

    hist = train_loop(
        net, it, val, cfg, seed, tmp_path / "best.pt", "cpu",
        state_path=state_path, stop=stop, on_epoch=on_epoch,
    )  # fmt: skip
    return net, hist


def test_resume_matches_uninterrupted(tmp_path):
    cfg = _cfg(max_epochs=6, patience=100)
    ref_net, ref_hist = _run_resumable(tmp_path / "ref", 0, cfg)
    state = tmp_path / "state.pt"
    with pytest.raises(StopRequested):
        _run_resumable(tmp_path / "run", 0, cfg, state_path=state, stop=_Stop(after=3))
    assert state.is_file()
    net, hist = _run_resumable(tmp_path / "run", 0, cfg, state_path=state)
    assert hist["train_loss"] == ref_hist["train_loss"]
    assert hist["val_mae"] == ref_hist["val_mae"]
    assert hist["best_epoch"] == ref_hist["best_epoch"]
    assert torch.equal(net.fc.weight, ref_net.fc.weight)


def test_stop_leaves_state_file_and_returns_no_history(tmp_path):
    cfg = _cfg(max_epochs=6, patience=100)
    seen = []
    state = tmp_path / "state.pt"
    with pytest.raises(StopRequested):
        _run_resumable(
            tmp_path, 0, cfg, state_path=state, stop=_Stop(after=2),
            on_epoch=lambda h: seen.append(len(h["val_mae"])),
        )  # fmt: skip
    assert state.is_file() and seen == [1, 2]


def test_corrupt_state_restarts_from_scratch(tmp_path, caplog):
    cfg = _cfg(max_epochs=4, patience=100)
    _, ref_hist = _run_resumable(tmp_path / "ref", 0, cfg)
    state = tmp_path / "state.pt"
    state.write_bytes(b"not a torch file")
    with caplog.at_level(logging.WARNING, logger="wa.train.trainer"):
        _, hist = _run_resumable(tmp_path / "run", 0, cfg, state_path=state)
    assert hist["train_loss"] == ref_hist["train_loss"]
    assert any("state" in r.message.lower() for r in caplog.records)


def _stopped_state(tmp_path, seed, cfg):
    state = tmp_path / "state.pt"
    with pytest.raises(StopRequested):
        _run_resumable(tmp_path / "first", seed, cfg, state_path=state, stop=_Stop(after=2))
    return state


def test_state_from_other_seed_not_loaded(tmp_path):
    cfg = _cfg(max_epochs=4, patience=100)
    state = _stopped_state(tmp_path, 1, cfg)
    _, ref = _run_resumable(tmp_path / "ref", 2, cfg)
    _, hist = _run_resumable(tmp_path / "run", 2, cfg, state_path=state)
    assert hist["train_loss"] == ref["train_loss"]


def test_state_from_other_max_epochs_not_loaded(tmp_path):
    state = _stopped_state(tmp_path, 0, _cfg(max_epochs=4, patience=100))
    cfg2 = _cfg(max_epochs=5, patience=100)
    _, ref = _run_resumable(tmp_path / "ref", 0, cfg2)
    _, hist = _run_resumable(tmp_path / "run", 0, cfg2, state_path=state)
    assert hist["train_loss"] == ref["train_loss"] and len(hist["train_loss"]) == 5


def test_state_removed_after_normal_finish(tmp_path):
    cfg = _cfg(max_epochs=3, patience=100)
    state = tmp_path / "state.pt"
    _run_resumable(tmp_path, 0, cfg, state_path=state)
    assert not state.exists()


def test_on_epoch_called_each_epoch(tmp_path):
    cfg = _cfg(max_epochs=3, patience=100)
    seen = []
    _run_resumable(tmp_path, 0, cfg, on_epoch=lambda h: seen.append(len(h["train_loss"])))
    assert seen == [1, 2, 3]
