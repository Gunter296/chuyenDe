import torch

from wa.config import load_config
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
