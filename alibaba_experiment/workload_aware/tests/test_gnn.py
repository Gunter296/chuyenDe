"""Test HeteroGNNGRU và bước huấn luyện theo block (Spec §4.4, §4.5, §12.2)."""

from __future__ import annotations

from unittest import mock

import pytest
import torch
from torch_geometric.data import HeteroData
from torch_geometric.transforms import ToUndirected

from wa.config import load_config
from wa.graph.snapshot import EDGE_SETS, FEATURES
from wa.models.hetero_gnn_gru import HeteroGNNGRU
from wa.train.trainer import gnn_block_step, set_seed

M = 4  # số machine trong graph tổng hợp
T = 3  # cửa sổ ngắn cho test (config dùng T = 12)
BLOCK = 5
N_H = 3


def _graph(edge_set: str, gen: torch.Generator) -> HeteroData:
    """HeteroData tổng hợp đúng schema của `build_snapshot` (cùng node type, edge type)."""
    use = EDGE_SETS[edge_set]
    g = HeteroData()
    g["machine"].x = torch.rand(M, len(FEATURES["machine"]), generator=gen)
    if "container" in use:
        n_c = 6
        g["container"].x = torch.rand(n_c, len(FEATURES["container"]), generator=gen)
        dst = torch.randint(0, M, (n_c,), generator=gen)
        g["container", "on", "machine"].edge_index = torch.stack([torch.arange(n_c), dst])
    if "instagg" in use:
        n_i, n_t = 5, 3
        g["instagg"].x = torch.rand(n_i, len(FEATURES["instagg"]), generator=gen)
        g["task"].x = torch.rand(n_t, len(FEATURES["task"]), generator=gen)
        m_dst = torch.randint(0, M, (n_i,), generator=gen)
        t_dst = torch.randint(0, n_t, (n_i,), generator=gen)
        g["instagg", "on", "machine"].edge_index = torch.stack([torch.arange(n_i), m_dst])
        g["instagg", "of", "task"].edge_index = torch.stack([torch.arange(n_i), t_dst])
    if "app" in use:
        n_a = 2
        g["app"].x = torch.rand(n_a, len(FEATURES["app"]), generator=gen)
        g["container", "in", "app"].edge_index = torch.stack(
            [torch.arange(6), torch.randint(0, n_a, (6,), generator=gen)]
        )
    return ToUndirected()(g)


def _graphs(edge_set: str, n: int, seed: int = 0) -> list[HeteroData]:
    gen = torch.Generator().manual_seed(seed)
    return [_graph(edge_set, gen) for _ in range(n)]


def _model(g: HeteroData) -> HeteroGNNGRU:
    in_dims = {nt: g[nt].x.shape[1] for nt in g.node_types}
    return HeteroGNNGRU(g.metadata(), in_dims, hidden=64, layers=2, n_h=N_H)


def test_block_equals_per_window() -> None:
    graphs = _graphs("full", BLOCK + T - 1)
    set_seed(0)
    model = _model(graphs[0]).eval()
    with torch.no_grad():
        out = model.forward_block(graphs, BLOCK, T)
        assert out.shape == (BLOCK, M, N_H, 2)
        for i in range(BLOCK):
            single = model.forward_block(graphs[i : i + T], 1, T)
            torch.testing.assert_close(out[i], single[0], atol=1e-5, rtol=0)


def test_encode_called_once_per_snapshot() -> None:
    graphs = _graphs("full", BLOCK + T - 1)
    set_seed(0)
    model = _model(graphs[0])
    with mock.patch.object(model, "encode", wraps=model.encode) as spy:
        model.forward_block(graphs, BLOCK, T)
    assert spy.call_count == BLOCK + T - 1


def test_no_future_leakage() -> None:
    # Origin i chỉ được thấy graphs[i : i + T]; đổi snapshot sau đó không đổi dự báo của i.
    graphs = _graphs("full", BLOCK + T - 1)
    set_seed(0)
    model = _model(graphs[0]).eval()
    with torch.no_grad():
        base = model.forward_block(graphs, BLOCK, T)
        changed = list(graphs)
        changed[T] = _graphs("full", 1, seed=99)[0]  # snapshot của origin 1
        out = model.forward_block(changed, BLOCK, T)
    torch.testing.assert_close(out[0], base[0], atol=0, rtol=0)
    assert not torch.allclose(out[1], base[1])


def test_overfit_tiny() -> None:
    cfg = load_config()
    graphs = _graphs("full", BLOCK + T - 1)
    gen = torch.Generator().manual_seed(1)
    item = {
        "graphs": graphs,
        "target": torch.randn(BLOCK, M, N_H, 2, generator=gen) * 0.5,
        "valid": torch.ones(BLOCK, M, N_H),
    }
    set_seed(0)
    model = _model(graphs[0])
    opt = torch.optim.Adam(model.parameters(), lr=float(cfg["train"]["lr"]))
    loss = torch.tensor(float("inf"))
    for _ in range(300):
        opt.zero_grad()
        loss = gnn_block_step(model, item, "cpu")
        loss.backward()
        opt.step()
    assert float(loss) < 1e-3


@pytest.mark.parametrize("edge_set", sorted(EDGE_SETS))
def test_each_edge_set_runs(edge_set: str) -> None:
    graphs = _graphs(edge_set, BLOCK + T - 1)
    set_seed(0)
    model = _model(graphs[0])
    out = model.forward_block(graphs, BLOCK, T)
    assert out.shape == (BLOCK, M, N_H, 2)
    assert torch.isfinite(out).all()


def test_masked_points_ignored() -> None:
    # Review Focus #1: target NaN tại valid = 0 không làm loss/grad thành NaN.
    graphs = _graphs("full", BLOCK + T - 1)
    target = torch.zeros(BLOCK, M, N_H, 2)
    valid = torch.ones(BLOCK, M, N_H)
    valid[:, 0, :] = 0
    target[:, 0] = float("nan")
    set_seed(0)
    model = _model(graphs[0])
    loss = gnn_block_step(model, {"graphs": graphs, "target": target, "valid": valid}, "cpu")
    loss.backward()
    assert torch.isfinite(loss)
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)


def test_block_step_rejects_bad_length() -> None:
    graphs = _graphs("full", BLOCK + T - 1)
    set_seed(0)
    model = _model(graphs[0])
    item = {
        "graphs": graphs[:BLOCK],  # thiếu snapshot đệm: T suy ra < 1
        "target": torch.zeros(BLOCK + 1, M, N_H, 2),
        "valid": torch.ones(BLOCK + 1, M, N_H),
    }
    with pytest.raises(ValueError):
        gnn_block_step(model, item, "cpu")


def test_non_destination_type_rejected() -> None:
    g = _graphs("full", 1)[0]
    in_dims = {nt: g[nt].x.shape[1] for nt in g.node_types}
    node_types, edge_types = g.metadata()
    keep = [et for et in edge_types if et[2] != "task"]  # task không còn là đích
    with pytest.raises(ValueError, match="task"):
        HeteroGNNGRU((node_types, keep), in_dims)


def test_forward_block_rejects_wrong_count() -> None:
    graphs = _graphs("full", BLOCK + T - 2)
    set_seed(0)
    model = _model(graphs[0])
    with pytest.raises(ValueError):
        model.forward_block(graphs, BLOCK, T)
