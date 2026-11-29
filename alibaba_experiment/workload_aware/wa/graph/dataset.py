"""Dataset theo block các origin liên tiếp cho huấn luyện full-graph (Spec §3.2, §4.3, §4.5)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import Dataset

from wa.data.scaling import DeltaScaler, FeatureScaler


def valid_origins(split: tuple[int, int], T: int, hmax: int) -> list[int]:  # noqa: N803
    """Các origin k hợp lệ của một đoạn split (Spec §3.2).

    Điều kiện: `split[0] <= k < split[1]`, `k - T + 1 >= 0` (đủ T bin lịch sử) và
    `k + hmax < split[1]` (target xa nhất vẫn nằm trong đoạn).

    Args:
        split: `(start, end)` half-open theo bin.
        T: Độ dài cửa sổ lịch sử (bin).
        hmax: Horizon lớn nhất (bin).

    Returns:
        Danh sách k tăng dần.
    """
    lo = max(split[0], T - 1)
    return list(range(lo, split[1] - hmax))


class BlockDataset(Dataset):
    """Mỗi item là một block các origin liên tiếp cùng các snapshot của chúng (Spec §4.5).

    Item `i` gồm (với `nb` origin của block, `H = len(horizons)`, `M` machine):
      - `graphs`: list HeteroData của bin `[k0 - T + 1, k0 + nb - 1]` (dài `T - 1 + nb`);
      - `target`: tensor `(nb, M, H, 2)` float32. Delta chuẩn hoá
        `(y_{k+h} - y_k - mu) / (sigma + eps)` nếu có `delta_scaler`; ngược lại Level Min-Max
        của y_{k+h}. Tại điểm `valid = 0` target đặt bằng 0 (không có Delta giả, không NaN);
      - `valid`: tensor `(nb, M, H)` float32 = mask_k · mask_{k+h} (Spec §4.3);
      - `y_k`: tensor `(nb, M, 2)` float32, % gốc;
      - `origins`: tensor `(nb,)` int64.
    Các block chỉ chứa origin hợp lệ và liên tiếp; block cuối (hoặc trước chỗ đứt) có thể ngắn.
    """

    def __init__(
        self,
        snap_dir: Path,
        origins: list[int],
        block: int,
        T: int,  # noqa: N803
        horizons: list[int],
        y_raw: np.ndarray,
        mask: np.ndarray,
        delta_scaler: DeltaScaler | None,
        level_scaler: FeatureScaler | None = None,
    ) -> None:
        """Tạo dataset.

        Args:
            snap_dir: Thư mục chứa `G_{k:04d}.pt`.
            origins: Các origin hợp lệ, tăng dần.
            block: Số origin tối đa mỗi block.
            T: Độ dài cửa sổ lịch sử (bin).
            horizons: Các horizon h (bin).
            y_raw: `(M, K, 2)` % gốc (CPU, MEM).
            mask: `(M, K)` mask 0/1.
            delta_scaler: Scaler Delta; `None` nghĩa là target kiểu Level (ablation).
            level_scaler: `FeatureScaler` có cột `cpu`, `mem` (thường là scaler của node
                machine); bắt buộc khi `delta_scaler is None`. (Tham số thêm so với brief:
                Level Min-Max cần min/max từ đoạn fit.)

        Raises:
            ValueError: `block < 1`, cả hai scaler đều `None`, hoặc origin có
                `k - T + 1 < 0` hay `k + max(horizons) >= K`.
        """
        if block < 1:
            raise ValueError(f"block phải >= 1, nhận {block}")
        if delta_scaler is None and level_scaler is None:
            raise ValueError("Cần delta_scaler hoặc level_scaler để chuẩn hoá target")
        y_raw = np.asarray(y_raw, dtype=np.float64)
        mask = np.asarray(mask)
        n_k = y_raw.shape[1]
        hmax = max(horizons)
        bad = [k for k in origins if k - T + 1 < 0 or k + hmax >= n_k]
        if bad:
            raise ValueError(
                f"origin không hợp lệ (cần k - T + 1 >= 0 và k + {hmax} < {n_k}): {bad[:5]}"
            )
        self.snap_dir = Path(snap_dir)
        self.T, self.horizons = T, list(horizons)
        self.y_raw, self.mask = y_raw, mask.astype(np.float64)
        self.delta_scaler, self.level_scaler = delta_scaler, level_scaler
        # Tách thành các đoạn origin liên tiếp rồi cắt theo `block`.
        self.blocks: list[list[int]] = []
        cur: list[int] = []
        for k in origins:
            if cur and (k != cur[-1] + 1 or len(cur) == block):
                self.blocks.append(cur)
                cur = []
            cur.append(k)
        if cur:
            self.blocks.append(cur)

    def __len__(self) -> int:
        """Số block."""
        return len(self.blocks)

    def _load(self, k: int) -> Any:
        """Nạp snapshot G_k từ đĩa."""
        path = self.snap_dir / f"G_{k:04d}.pt"
        if not path.is_file():
            raise FileNotFoundError(
                f"Thiếu snapshot {path}; chạy scripts/02_precompute_snapshots.py"
            )
        return torch.load(path, weights_only=False)

    def __getitem__(self, i: int) -> dict[str, Any]:
        """Trả về block `i` (xem docstring lớp)."""
        ks = np.asarray(self.blocks[i], dtype=np.int64)
        graphs = [self._load(k) for k in range(int(ks[0]) - self.T + 1, int(ks[-1]) + 1)]
        hs = np.asarray(self.horizons, dtype=np.int64)
        y_k = self.y_raw[:, ks, :].transpose(1, 0, 2)  # (nb, M, 2)
        # y_{k+h}: (M, nb, H, 2) -> (nb, M, H, 2)
        y_f = self.y_raw[:, ks[:, None] + hs[None, :], :].transpose(1, 0, 2, 3)
        # M_{m,k,h} = mask_{m,k} * mask_{m,k+h}: phủ cả hai đầu (Spec §4.3)
        m_k = self.mask[:, ks].T  # (nb, M)
        m_f = self.mask[:, ks[:, None] + hs[None, :]].transpose(1, 0, 2)  # (nb, M, H)
        valid = m_k[:, :, None] * m_f
        if self.delta_scaler is not None:
            # Delta~ = (y_{k+h} - y_k - mu) / (sigma + eps)
            target = self.delta_scaler.transform(y_f - y_k[:, :, None, :])
        else:
            sc = self.level_scaler
            assert sc is not None  # đã kiểm ở __init__
            # y~ = (y - min_fit) / (max_fit - min_fit + eps), kênh 0 = cpu, 1 = mem
            lo = np.array([sc.min["cpu"], sc.min["mem"]])
            hi = np.array([sc.max["cpu"], sc.max["mem"]])
            target = (y_f - lo) / (hi - lo + sc.eps)
        # Điểm mask = 0: y có thể là 0 giả -> không để lọt vào target.
        target = np.where(valid[..., None] > 0, target, 0.0)
        return {
            "graphs": graphs,
            "target": torch.from_numpy(target.astype(np.float32)),
            "valid": torch.from_numpy(valid.astype(np.float32)),
            "y_k": torch.from_numpy(np.ascontiguousarray(y_k).astype(np.float32)),
            "origins": torch.from_numpy(ks),
        }
