"""Đọc CSV lớn theo chunk, lọc machine ngay trong từng chunk (Spec §2, §3.1)."""

from __future__ import annotations

import logging
from collections.abc import Iterator
from pathlib import Path

import pandas as pd

from wa.data.schema import HAS_HEADER, SCHEMAS

logger = logging.getLogger(__name__)

# Chunk mặc định; trùng `io.chunksize` trong configs/default.yaml.
DEFAULT_CHUNKSIZE = 2_000_000


def iter_csv(
    name: str,
    data_dir: Path,
    usecols: list[str] | None = None,
    machines: set[str] | None = None,
    chunksize: int = DEFAULT_CHUNKSIZE,
) -> Iterator[pd.DataFrame]:
    """Đọc `data_dir/{name}.csv` theo từng chunk.

    Chỉ giữ dòng có `machine_id` thuộc `machines` (lọc trong từng chunk để không nạp cả
    file 8 GB vào RAM). Index của mỗi chunk được reset về 0..n-1.

    Args:
        name: Tên file không đuôi, khóa của `SCHEMAS` (vd. `container_meta`).
        data_dir: Thư mục chứa các CSV.
        usecols: Cột cần giữ (thứ tự theo file); None là giữ tất cả.
        machines: Tập `machine_id` cần giữ; None là không lọc.
        chunksize: Số dòng mỗi chunk (dòng, trước khi lọc).

    Yields:
        DataFrame mỗi chunk, shape `(<=chunksize, len(usecols))`.

    Raises:
        ValueError: `name` không có trong schema, hoặc `usecols` chứa cột lạ, hoặc lọc
            machine trên file không có cột `machine_id`.
        FileNotFoundError: Không thấy file CSV.
    """
    if name not in SCHEMAS:
        raise ValueError(f"Tên file không rõ: {name!r}; hợp lệ: {sorted(SCHEMAS)}")
    path = Path(data_dir) / f"{name}.csv"
    if not path.is_file():
        raise FileNotFoundError(f"Không thấy file dữ liệu {name}.csv tại {path}")
    cols = SCHEMAS[name]
    if usecols is not None:
        unknown = [c for c in usecols if c not in cols]
        if unknown:
            raise ValueError(f"Cột không có trong {name}: {unknown}")
    if machines is not None and "machine_id" not in cols:
        raise ValueError(f"{name} không có cột machine_id để lọc")

    # Cần đọc machine_id để lọc dù người gọi không xin cột này; bỏ đi sau khi lọc.
    read_cols = None
    if usecols is not None:
        read_cols = list(usecols)
        if machines is not None and "machine_id" not in read_cols:
            read_cols.append("machine_id")
    kwargs: dict = {"usecols": read_cols, "chunksize": chunksize}
    if HAS_HEADER[name]:
        kwargs["header"] = 0
    else:
        kwargs.update(header=None, names=cols)
    logger.debug("Đọc %s (chunksize=%d)", path, chunksize)
    for chunk in pd.read_csv(path, **kwargs):
        if machines is not None:
            chunk = chunk[chunk["machine_id"].isin(machines)]
        if usecols is not None:
            chunk = chunk[usecols]
        yield chunk.reset_index(drop=True)
