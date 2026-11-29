"""Chạy resumable: run có file DONE thì bỏ qua, run dở thì xóa và chạy lại (Spec §12.3)."""

from __future__ import annotations

import logging
import shutil
from collections.abc import Callable
from pathlib import Path

logger = logging.getLogger(__name__)

DONE_NAME = "DONE"


def setup_logging(log_path: Path) -> None:
    """Ghi log ra file và console.

    Args:
        log_path: File log; thư mục cha được tạo nếu chưa có.
    """
    log_path = Path(log_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        handlers=[logging.FileHandler(log_path, encoding="utf-8"), logging.StreamHandler()],
        force=True,
    )


def run_once(run_dir: Path, fn: Callable[[Path], None]) -> bool:
    """Chạy `fn(run_dir)` đúng một lần.

    Nếu `DONE` đã có thì bỏ qua. Nếu không, xóa nội dung dở trong `run_dir` để kết quả
    không bị trộn, gọi `fn`, rồi ghi `DONE` (chỉ khi fn không ném lỗi).

    Args:
        run_dir: Thư mục của run.
        fn: Hàm nhận `run_dir`.

    Returns:
        True nếu đã chạy, False nếu bỏ qua.
    """
    run_dir = Path(run_dir)
    if (run_dir / DONE_NAME).exists():
        logger.info("Bỏ qua (DONE): %s", run_dir)
        return False
    if run_dir.exists():
        shutil.rmtree(run_dir)
    run_dir.mkdir(parents=True)
    fn(run_dir)
    (run_dir / DONE_NAME).write_text("ok", encoding="utf-8")
    return True


def stage_marker(stage_dir: Path) -> Path:
    """Đường dẫn file `DONE` của một stage (Spec §12.3)."""
    return Path(stage_dir) / DONE_NAME


def mark_stage_done(stage_dir: Path) -> None:
    """Ghi file `DONE` của stage (tạo thư mục nếu chưa có), để `run_all` bỏ qua khi chạy lại.

    Args:
        stage_dir: Thư mục marker của stage, ví dụ `cache/stages/01`.
    """
    stage_dir = Path(stage_dir)
    stage_dir.mkdir(parents=True, exist_ok=True)
    stage_marker(stage_dir).write_text("ok", encoding="utf-8")
