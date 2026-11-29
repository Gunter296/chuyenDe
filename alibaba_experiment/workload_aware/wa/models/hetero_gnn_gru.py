"""Heterogeneous GraphSAGE + GRU dự báo Delta CPU/MEM cho mọi machine (Spec §4.4, §12.2)."""

from __future__ import annotations

import torch
from torch import nn
from torch_geometric.data import HeteroData
from torch_geometric.nn import HeteroConv, SAGEConv

_MACHINE = "machine"


class HeteroGNNGRU(nn.Module):
    """GraphSAGE dị thể trên từng snapshot G_k, rồi GRU trượt theo thời gian (Spec §4.4).

    Các bước (Spec §4.4):
      (1) h_v^(0) = W_tau x_v + b_tau, một `Linear` riêng cho mỗi node type tau;
      (2) `layers` lớp `HeteroConv({r: SAGEConv(hidden, hidden, aggr="mean")}, aggr="sum")`:
          h_v^(l+1) = ReLU( sum_{r in R(tau)} [W_self_{r,l} h_v^(l)
                          + W_nbr_{r,l} mean_{u in N_r(v)} h_u^(l) + b_{r,l}] ),
          ReLU áp dụng cho từng node type, ở mọi layer;
      (3) z_{m,k} = h_m^(L) trên G_k, trọng số GNN dùng chung cho mọi bin;
      (4) `nn.GRU(hidden, hidden)` với s_0 = 0 chạy trên z_{m,k-T+1}, ..., z_{m,k};
      (5) Delta~_hat_{m,k} = W_o s_{m,k} + b_o, reshape thành `(n_h, 2)`.
    """

    def __init__(
        self,
        metadata: tuple[list[str], list[tuple[str, str, str]]],
        in_dims: dict[str, int],
        hidden: int = 64,
        layers: int = 2,
        n_h: int = 3,
    ) -> None:
        """Khởi tạo model.

        Args:
            metadata: `HeteroData.metadata()` = `(node_types, edge_types)` của snapshot (sau
                `ToUndirected`).
            in_dims: Số feature đầu vào của mỗi node type (Spec §4.2).
            hidden: Số chiều embedding và hidden state GRU (config `hidden`).
            layers: Số lớp GraphSAGE (config `gnn_layers`).
            n_h: Số horizon |H|.

        Raises:
            ValueError: Không có node `machine`, có node type không là đích của relation nào
                (HeteroConv sẽ làm mất node đó, Spec §4.4), hoặc `in_dims` thiếu node type.
        """
        super().__init__()
        node_types, edge_types = metadata
        node_types, edge_types = list(node_types), [tuple(et) for et in edge_types]
        if _MACHINE not in node_types:
            raise ValueError(f"metadata thiếu node type {_MACHINE!r}: {node_types}")
        dests = {et[2] for et in edge_types}
        not_dest = sorted(set(node_types) - dests)
        if not_dest:
            raise ValueError(
                f"Node type không là đích của relation nào (HeteroConv sẽ bỏ): {not_dest}"
            )
        missing = sorted(set(node_types) - set(in_dims))
        if missing:
            raise ValueError(f"in_dims thiếu node type: {missing}")
        self.node_types = node_types
        self.n_h = n_h
        self.proj = nn.ModuleDict({nt: nn.Linear(int(in_dims[nt]), hidden) for nt in node_types})
        self.convs = nn.ModuleList(
            [
                HeteroConv(
                    {et: SAGEConv(hidden, hidden, aggr="mean") for et in edge_types}, aggr="sum"
                )
                for _ in range(layers)
            ]
        )
        self.gru = nn.GRU(hidden, hidden, batch_first=True)
        self.out = nn.Linear(hidden, n_h * 2)

    def encode(self, g: HeteroData) -> torch.Tensor:
        """Embedding machine z_k = h_machine^(L) của một snapshot (Spec §4.4(1)-(3)).

        Args:
            g: Snapshot G_k có cùng schema với `metadata` lúc khởi tạo.

        Returns:
            Tensor `(M, hidden)`, theo thứ tự node machine của `g`.
        """
        x: dict[str, torch.Tensor] = {nt: self.proj[nt](g[nt].x) for nt in self.node_types}
        for conv in self.convs:
            x = conv(x, g.edge_index_dict)
            # ReLU sau phép cộng giữa các relation, riêng từng node type (Spec §4.4(2)).
            x = {nt: torch.relu(h) for nt, h in x.items()}
        return x[_MACHINE]

    def forward_block(self, graphs: list[HeteroData], block: int, T: int) -> torch.Tensor:  # noqa: N803
        """Dự báo cho `block` origin liên tiếp, mỗi snapshot chỉ encode một lần (Spec §12.2).

        `graphs[j]` là G_{k0-T+1+j}. Origin thứ i (bin k0 + i) chỉ dùng cửa sổ
        `graphs[i : i + T]` = G_{k0+i-T+1..k0+i}, nên không có leakage từ tương lai.

        Args:
            graphs: `block + T - 1` snapshot liên tiếp, cùng số machine M.
            block: Số origin của block.
            T: Độ dài cửa sổ lịch sử (bin, config `T`).

        Returns:
            Tensor `(block, M, n_h, 2)`: Delta chuẩn hoá dự báo (hoặc Level Min-Max ở ablation).

        Raises:
            ValueError: `block < 1`, `T < 1`, sai số snapshot hoặc số machine khác nhau.
        """
        if block < 1 or T < 1:
            raise ValueError(f"Cần block >= 1 và T >= 1, nhận block={block}, T={T}")
        if len(graphs) != block + T - 1:
            raise ValueError(f"Cần block + T - 1 = {block + T - 1} snapshot, nhận {len(graphs)}")
        z = [self.encode(g) for g in graphs]  # mỗi snapshot đúng một lần
        if len({e.shape[0] for e in z}) != 1:
            raise ValueError(f"Số machine khác nhau giữa các snapshot: {[e.shape[0] for e in z]}")
        zs = torch.stack(z)  # (block + T - 1, M, hidden)
        n_m, hid = zs.shape[1], zs.shape[2]
        # unfold theo trục thời gian: cửa sổ i = zs[i : i + T] -> (block, M, hidden, T)
        win = zs.unfold(0, T, 1).permute(0, 1, 3, 2).reshape(block * n_m, T, hid)
        _, s_last = self.gru(win)  # s_0 = 0 (mặc định của nn.GRU); s_last: (1, block*M, hid)
        return self.out(s_last[-1]).view(block, n_m, self.n_h, 2)

    def forward(self, graphs: list[HeteroData], block: int, T: int) -> torch.Tensor:  # noqa: N803
        """Bí danh của `forward_block` để dùng như một `nn.Module` thông thường."""
        return self.forward_block(graphs, block, T)
