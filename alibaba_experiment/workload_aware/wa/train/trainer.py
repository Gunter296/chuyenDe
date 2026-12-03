"""Loss có mask, đưa Delta về thang %, vòng huấn luyện có early stopping (Spec §4.3-§4.5)."""

from __future__ import annotations

import copy
import logging
import os
import random
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import torch
from torch import nn

from wa.data.scaling import DeltaScaler
from wa.stop import StopRequested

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


def _rng_state() -> dict[str, Any]:
    """Trạng thái RNG của random, numpy, torch CPU và CUDA (để resume giữ nguyên thứ tự dữ liệu)."""
    cuda = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    return {
        "random": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "cuda": cuda,
    }


def _set_rng_state(st: dict[str, Any]) -> None:
    random.setstate(st["random"])
    np.random.set_state(st["numpy"])
    torch.set_rng_state(st["torch"])
    if st.get("cuda") is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(st["cuda"])


def _save_atomic(obj: Any, path: Path) -> None:
    """Ghi `obj` bằng `torch.save` nguyên tử: ghi `.tmp` rồi `os.replace`."""
    tmp = path.with_name(path.name + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def _try_load_state(
    state_path: Path,
    model: nn.Module,
    opt: torch.optim.Optimizer,
    ckpt_path: Path,
    seed: int,
    tc: dict[str, Any],
) -> tuple[dict[str, Any], int, int] | None:
    """Nạp state resume; trả `(hist, bad, next_epoch)` hoặc None (và xoá state) nếu không dùng được.

    Không dùng được khi file hỏng/cụt, khác `seed`, `lr` hay `max_epochs`, hoặc thiếu checkpoint
    tốt nhất mà state tuyên bố đã có.
    """
    if not state_path.is_file():
        return None
    init_sd = copy.deepcopy(model.state_dict())
    try:
        st = torch.load(state_path, map_location="cpu", weights_only=False)
        same = (
            st["seed"] == seed
            and st["lr"] == float(tc["lr"])
            and st["max_epochs"] == int(tc["max_epochs"])
        )
        if not same:
            raise ValueError("khác seed, lr hoặc max_epochs")
        if st["hist"]["best_epoch"] >= 0 and not ckpt_path.is_file():
            raise ValueError("thiếu checkpoint tốt nhất")
        model.load_state_dict(st["model"])
        opt.load_state_dict(st["opt"])
        _set_rng_state(st["rng"])
        logger.info("Resume từ epoch %d (%s)", st["next_epoch"], state_path)
        return st["hist"], int(st["bad"]), int(st["next_epoch"])
    except Exception as exc:  # noqa: BLE001 (state hỏng bất kỳ kiểu nào thì train lại từ đầu)
        logger.warning(
            "Bỏ qua state resume %s (%s: %s); train lại từ đầu", state_path, type(exc).__name__, exc
        )
        model.load_state_dict(init_sd)
        state_path.unlink(missing_ok=True)
        return None


def train_loop(
    model: nn.Module,
    train_iter_fn: Callable[[], Iterable[torch.Tensor]],
    val_mae_fn: Callable[[nn.Module], float],
    cfg: dict[str, Any],
    seed: int,
    ckpt_path: Path,
    device: torch.device | str,
    *,
    state_path: Path | None = None,
    stop: Any | None = None,
    on_epoch: Callable[[dict[str, Any]], None] | None = None,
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
        state_path: File trạng thái để resume (model, optimizer, history, RNG). Có thì cuối mỗi
            epoch (trừ epoch cuối) ghi nguyên tử file này; đầu hàm nếu file hợp lệ (cùng seed, lr,
            max_epochs) thì tiếp tục từ epoch kế tiếp, nếu hỏng hay khác cấu hình thì ghi WARNING,
            xoá và train lại từ đầu. File bị xoá khi train kết thúc bình thường.
        stop: Đối tượng có `should_stop() -> bool` (thường là `wa.stop.StopCondition`), kiểm tra
            cuối mỗi epoch đã lưu state.
        on_epoch: Gọi với `hist` sau mỗi epoch (để ghi lịch sử dở cho trang theo dõi).

    Returns:
        history gồm `train_loss` (trung bình mỗi epoch), `val_mae`, `best_epoch` (chỉ số từ 0),
        `best_val_mae`, `stopped_epoch` (chỉ số epoch cuối đã chạy).

    Raises:
        ValueError: `train_iter_fn` không sinh batch nào trong một epoch.
        StopRequested: `stop.should_stop()` True sau một epoch (state đã lưu, chưa train xong).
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
    start = 0
    if state_path is not None:
        state_path = Path(state_path)
        loaded = _try_load_state(state_path, model, opt, ckpt_path, seed, tc)
        if loaded is not None:
            hist, bad, start = loaded
    max_epochs = int(tc["max_epochs"])
    for epoch in range(start, max_epochs):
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
        if on_epoch is not None:
            on_epoch(hist)
        if bad >= int(tc["patience"]):
            logger.info("Early stopping tại epoch %d", epoch)
            break
        if epoch + 1 < max_epochs:
            if state_path is not None:
                _save_atomic(
                    {
                        "model": model.state_dict(),
                        "opt": opt.state_dict(),
                        "hist": hist,
                        "bad": bad,
                        "next_epoch": epoch + 1,
                        "seed": seed,
                        "lr": float(tc["lr"]),
                        "max_epochs": max_epochs,
                        "rng": _rng_state(),
                    },
                    state_path,
                )
            if stop is not None and stop.should_stop():
                raise StopRequested(f"dừng sau epoch {epoch}")
    if hist["best_epoch"] < 0:
        logger.warning("val MAE không hữu hạn ở mọi epoch: giữ trọng số epoch cuối")
        torch.save(model.state_dict(), ckpt_path)
    else:
        model.load_state_dict(torch.load(ckpt_path, map_location=device))
    if state_path is not None:
        state_path.unlink(missing_ok=True)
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
