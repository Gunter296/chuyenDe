"""Loss có mask, đưa Delta về thang %, vòng huấn luyện có early stopping (Spec §4.3-§4.5)."""

from __future__ import annotations

import logging
import random
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import torch
from torch import nn

from wa.data.scaling import DeltaScaler

if TYPE_CHECKING:
    from wa.models.hetero_gnn_gru import HeteroGNNGRU

logger = logging.getLogger(__name__)

_PCT_MIN, _PCT_MAX = 0.0, 100.0  # biên thang % (Spec §4.3: clip y_hat vào [0, 100])


def masked_mse(pred: torch.Tensor, target: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    """MSE có mask, chuẩn hoá theo số phần tử hợp lệ trên cả (m, h, c) (Spec §4.4(6)).

    Công thức: L = sum(M * (pred - target)^2) / (2 * sum(M)), với M = valid theo (m, h),
    nhân 2 vì mỗi điểm hợp lệ có đủ 2 resource c. Mask đã phủ cả hai đầu (mask_k và
    mask_{k+h}, Spec §4.3), nên điểm valid = 0 bị loại hoàn toàn, kể cả khi pred/target là
    NaN hoặc inf (dùng `torch.where` thay vì nhân, vì 0 * NaN = NaN).

    Args:
        pred: Dự báo, shape `(..., H, 2)`.
        target: Target cùng shape với `pred`.
        valid: Mask `(..., H)`, 1 nếu hợp lệ, 0 nếu không.

    Returns:
        Scalar. Bằng 0 (vẫn có grad) nếu không có điểm hợp lệ nào.

    Raises:
        ValueError: Shape không khớp.
    """
    if pred.shape != target.shape or valid.shape != pred.shape[:-1] or pred.shape[-1] != 2:
        raise ValueError(
            f"Shape không khớp: pred {tuple(pred.shape)}, target {tuple(target.shape)}, "
            f"valid {tuple(valid.shape)}"
        )
    keep = (valid > 0).unsqueeze(-1)
    diff = torch.where(keep, pred - target, torch.zeros_like(pred))
    n_valid = (valid > 0).sum()
    # Nhánh rỗng: pred.sum() * 0 giữ đồ thị grad (grad = 0) nhưng không sinh NaN.
    if n_valid.item() == 0:
        return torch.where(keep, pred, torch.zeros_like(pred)).sum() * 0.0
    return (diff**2).sum() / (2.0 * n_valid.to(pred.dtype))


def reconstruct_delta(y_k: np.ndarray, delta_hat: np.ndarray, scaler: DeltaScaler) -> np.ndarray:
    """Đưa Delta chuẩn hoá về dự báo thang % (Spec §4.3).

    Công thức: y_hat = y_k + sigma * delta_hat + mu, rồi clip vào [0, 100].
    `scaler.inverse` tính delta_hat * (sigma + eps) + mu.

    Args:
        y_k: Giá trị % gốc tại origin, shape `(..., H, 2)` (đã broadcast theo H) hoặc
            broadcast được tới `delta_hat`.
        delta_hat: Delta chuẩn hoá dự báo, shape `(..., H, 2)`.
        scaler: DeltaScaler đã fit (chỉ trên đoạn fit).

    Returns:
        Dự báo cùng shape `delta_hat`, đơn vị %, trong [0, 100].
    """
    y_hat = np.asarray(y_k) + scaler.inverse(delta_hat)
    return np.clip(y_hat, _PCT_MIN, _PCT_MAX)


def set_seed(seed: int) -> None:
    """Đặt seed cho random, numpy, torch (CPU và CUDA).

    Gọi hàm này **trước khi dựng model**, để khởi tạo trọng số phụ thuộc vào `seed`.
    `train_loop` gọi lại hàm này để cố định thứ tự dữ liệu và dropout (nếu có).

    Args:
        seed: Seed nguyên (Spec §12: seed forecasting 0..4).
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def train_loop(
    model: nn.Module,
    train_iter_fn: Callable[[], Iterable[torch.Tensor]],
    val_mae_fn: Callable[[nn.Module], float],
    cfg: dict[str, Any],
    seed: int,
    ckpt_path: Path,
    device: torch.device | str,
) -> dict[str, Any]:
    """Huấn luyện với Adam, grad clip, early stopping theo MAE val, lưu checkpoint tốt nhất.

    Mỗi epoch: gọi `train_iter_fn()` để lấy các loss scalar (mỗi phần tử là loss của một batch,
    tính bằng model đang ở train mode, còn graph). Sau epoch gọi `val_mae_fn(model)` (MAE thang
    %, model ở eval mode). Cải thiện nghiêm ngặt thì lưu state_dict; sau `patience` epoch liên
    tiếp không cải thiện thì dừng (Spec §4.5). Hyperparameter lấy từ `cfg["train"]`: lr,
    max_epochs, patience, grad_clip. Hàm gọi `set_seed(seed)` ở đầu; muốn init trọng số phụ thuộc
    seed thì người gọi phải gọi `set_seed(seed)` trước khi dựng model.

    Khi kết thúc, **model được nạp lại trọng số tốt nhất theo val MAE** (không phải trọng số của
    epoch cuối). Nếu val không bao giờ hữu hạn (toàn NaN), lưu trọng số cuối làm checkpoint và
    ghi WARNING.

    Args:
        model: Model cần train (được chuyển lên `device`).
        train_iter_fn: Hàm không tham số, trả iterable các loss scalar của một epoch.
        val_mae_fn: Hàm `model -> MAE val (%)`.
        cfg: Cấu hình từ `wa.config` (cần khoá `train`).
        seed: Seed cho torch, numpy, random.
        ckpt_path: Đường dẫn file checkpoint (state_dict tốt nhất).
        device: Device của model.

    Returns:
        history gồm `train_loss` (trung bình mỗi epoch), `val_mae`, `best_epoch` (chỉ số từ 0),
        `best_val_mae`, `stopped_epoch` (chỉ số epoch cuối đã chạy).

    Raises:
        ValueError: `train_iter_fn` không sinh batch nào trong một epoch.
    """
    tc = cfg["train"]
    set_seed(seed)
    model.to(device)
    opt = torch.optim.Adam(model.parameters(), lr=float(tc["lr"]))
    ckpt_path = Path(ckpt_path)
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)

    hist: dict[str, Any] = {
        "train_loss": [],
        "val_mae": [],
        "best_epoch": -1,
        "best_val_mae": float("inf"),
        "stopped_epoch": -1,
    }
    bad = 0
    for epoch in range(int(tc["max_epochs"])):
        model.train()
        losses: list[float] = []
        for loss in train_iter_fn():
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), float(tc["grad_clip"]))
            opt.step()
            losses.append(float(loss.detach()))
        if not losses:
            raise ValueError("train_iter_fn không sinh batch nào")
        model.eval()
        val = float(val_mae_fn(model))
        hist["train_loss"].append(float(np.mean(losses)))
        hist["val_mae"].append(val)
        hist["stopped_epoch"] = epoch
        logger.info("epoch %d: loss=%.5f val_mae=%.4f", epoch, hist["train_loss"][-1], val)
        if val < hist["best_val_mae"]:
            hist["best_val_mae"], hist["best_epoch"], bad = val, epoch, 0
            torch.save(model.state_dict(), ckpt_path)
        else:
            bad += 1
            if bad >= int(tc["patience"]):
                logger.info("Early stopping tại epoch %d", epoch)
                break
    if hist["best_epoch"] < 0:
        logger.warning("val MAE không hữu hạn ở mọi epoch: giữ trọng số epoch cuối")
        torch.save(model.state_dict(), ckpt_path)
    else:
        model.load_state_dict(torch.load(ckpt_path, map_location=device))
    return hist


def gnn_block_step(
    model: HeteroGNNGRU, item: dict[str, Any], device: torch.device | str
) -> torch.Tensor:
    """Loss của một block `BlockDataset` cho `HeteroGNNGRU` (Spec §4.4(6), §4.5, §12.2).

    Số origin `nb = target.shape[0]`; T suy ra từ độ dài `graphs`: `T = len(graphs) - nb + 1`
    (BlockDataset nạp `T - 1` snapshot đệm trước origin đầu). Loss là `masked_mse`:
    L = sum(M * (pred - target)^2) / (2 * sum(M)), điểm `valid = 0` bị loại (Review Focus #1).
    Snapshot được chuyển sang `device` tại chỗ (BlockDataset nạp bản mới từ đĩa mỗi lần).

    Args:
        model: `HeteroGNNGRU`.
        item: Một phần tử của `BlockDataset`: `graphs` (list HeteroData), `target`
            `(nb, M, H, 2)`, `valid` `(nb, M, H)`.
        device: Device tính toán.

    Returns:
        Loss scalar (còn graph để `backward`).

    Raises:
        ValueError: Số snapshot không đủ cho T >= 1.
    """
    graphs = item["graphs"]
    target = item["target"].to(device)
    valid = item["valid"].to(device)
    n_b = int(target.shape[0])
    t_win = len(graphs) - n_b + 1
    if t_win < 1:
        raise ValueError(f"Cần ít nhất {n_b} snapshot cho {n_b} origin, nhận {len(graphs)}")
    pred = model.forward_block([g.to(device) for g in graphs], n_b, t_win)
    return masked_mse(pred, target, valid)
