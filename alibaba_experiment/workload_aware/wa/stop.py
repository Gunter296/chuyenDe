"""Điều kiện dừng sạch dùng chung cho các stage (chia lượt chạy).

Dừng sạch nghĩa là kết thúc ở một ranh giới an toàn (giữa hai run, hoặc cuối một epoch đã lưu
trạng thái) thay vì bị ngắt cứng. Stage dừng sớm thoát với mã `EXIT_STOPPED` để `run_all` phân
biệt với lỗi.
"""

from __future__ import annotations

import argparse
import logging
import signal
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from types import FrameType
from typing import NoReturn

logger = logging.getLogger(__name__)

EXIT_STOPPED = 75  # EX_TEMPFAIL: dừng chủ động, chạy lại đúng lệnh cũ để tiếp tục


class StopRequested(Exception):  # noqa: N818 (tên cố định theo giao diện của plan)
    """Ném ra khi một việc đang dở phải dừng ngay sau khi đã lưu trạng thái để resume."""


@dataclass
class StopCondition:
    """Khi nào cần dừng sạch.

    Attributes:
        stop_file: Tồn tại file này thì dừng (người dùng tạo file `STOP`).
        deadline: Thời điểm (`time.time()`) hết hạn; None là không giới hạn giờ.
        max_runs: Số run mới tối đa trong lần gọi này; None là không giới hạn.
        runs_done: Số run mới đã chạy xong (tăng bằng `note_run`).
        interrupted: True sau khi nhận Ctrl+C lần đầu (xem `install_sigint`).
    """

    stop_file: Path | None = None
    deadline: float | None = None
    max_runs: int | None = None
    runs_done: int = 0
    interrupted: bool = False

    @classmethod
    def from_args(
        cls, stop_file: Path | None, time_limit_s: float | None, max_runs: int | None
    ) -> StopCondition:
        """Dựng từ tham số dòng lệnh; `time_limit_s` tính từ lúc gọi hàm."""
        deadline = None if time_limit_s is None else time.time() + float(time_limit_s)
        return cls(
            stop_file=None if stop_file is None else Path(stop_file),
            deadline=deadline,
            max_runs=max_runs,
        )

    def reason(self) -> str:
        """Lý do dừng hiện tại (chuỗi rỗng nếu chưa cần dừng)."""
        if self.interrupted:
            return "nhận Ctrl+C"
        if self.stop_file is not None and self.stop_file.exists():
            return f"có file STOP ({self.stop_file})"
        if self.deadline is not None and time.time() >= self.deadline:
            return "hết --time-limit"
        if self.max_runs is not None and self.runs_done >= self.max_runs:
            return f"đã chạy đủ --max-runs {self.max_runs}"
        return ""

    def should_stop(self) -> bool:
        """True nếu phải dừng sạch ở ranh giới kế tiếp."""
        return bool(self.reason())

    def note_run(self) -> None:
        """Ghi nhận một run mới vừa chạy xong."""
        self.runs_done += 1


def install_sigint(stop: StopCondition) -> None:
    """Ctrl+C lần đầu đặt `stop.interrupted` (dừng sạch); lần hai ném `KeyboardInterrupt`."""

    def handler(signum: int, frame: FrameType | None) -> None:
        if stop.interrupted:
            raise KeyboardInterrupt
        stop.interrupted = True

    signal.signal(signal.SIGINT, handler)


def add_stop_args(ap: argparse.ArgumentParser) -> None:
    """Thêm cờ chia lượt `--time-limit`, `--max-runs`, `--stop-file` vào parser của một stage."""
    ap.add_argument("--time-limit", type=float, default=None, help="dừng sạch sau ngần này giây")
    ap.add_argument("--max-runs", type=int, default=None, help="chỉ chạy tối đa N run mới")
    ap.add_argument("--stop-file", type=Path, default=None, help="tồn tại file này thì dừng sạch")


def stop_from_args(args: argparse.Namespace, results_dir: Path) -> StopCondition:
    """Dựng `StopCondition` từ cờ của `add_stop_args` và cài xử lý Ctrl+C.

    File STOP mặc định là `results_dir/STOP` (đã scope theo budget).
    """
    stop_file = args.stop_file or Path(results_dir) / "STOP"
    stop = StopCondition.from_args(stop_file, args.time_limit, args.max_runs)
    install_sigint(stop)
    return stop


def note_stopped(
    results_dir: Path, tag: str, done: int, total: int, stop: StopCondition
) -> NoReturn:
    """Ghi dòng "dừng chủ động" vào log và `progress.log` rồi thoát với `EXIT_STOPPED`."""
    msg = (
        f"[{tag}] dừng chủ động: {done}/{total} run xong, còn {total - done} ({stop.reason()}); "
        "chạy lại đúng lệnh cũ để tiếp tục"
    )
    logger.info(msg)
    path = Path(results_dir) / "progress.log"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {msg}\n")
    sys.exit(EXIT_STOPPED)
