import torch

from wa.config import load_config, split_bounds
from wa.env import env_report, get_device
from wa.runner import run_once


def test_split_bounds():
    assert split_bounds(2304) == {
        "fit": (0, 1612),
        "val": (1612, 1728),
        "cal": (1728, 1843),
        "test": (1843, 2304),
    }


def test_config_paths(tmp_path, monkeypatch):
    monkeypatch.setenv("WA_DATA_DIR", str(tmp_path))
    cfg = load_config()
    assert cfg["data_dir"] == tmp_path and cfg["horizons"] == [1, 3, 6]
    assert cfg["cache_dir"].is_absolute() and cfg["results_dir"].is_absolute()


def test_config_constants():
    cfg = load_config()
    assert cfg["n_bins"] == 2304 and cfg["theta_metric"] == [80, 90]
    assert cfg["moms"]["tau_or"] == [0.3, 0.5, 0.7]
    assert "B" in cfg["budget"] and "A" in cfg["budget"] and "smoke" in cfg["budget"]


def test_device_fallback_cpu(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert get_device().type == "cpu"


def test_env_report_keys():
    rep = env_report()
    for k in (
        "python",
        "torch",
        "cuda_available",
        "cuda_version",
        "gpu_name",
        "ram_total_gb",
        "ram_free_gb",
        "cpu_count",
    ):
        assert k in rep


def test_run_once_skips_done(tmp_path):
    calls = []
    assert run_once(tmp_path / "r", lambda d: calls.append(1)) is True
    assert run_once(tmp_path / "r", lambda d: calls.append(1)) is False
    assert calls == [1]


def test_run_once_cleans_partial(tmp_path):
    d = tmp_path / "r"
    d.mkdir()
    (d / "stale.txt").write_text("x")
    run_once(d, lambda p: None)
    assert not (d / "stale.txt").exists() and (d / "DONE").exists()
