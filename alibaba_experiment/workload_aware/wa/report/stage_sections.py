"""Nội dung riêng của từng trang stage (Spec §5.3-§5.5 của thiết kế 2026-12-03).

Task này chỉ có khung: `sections_for` trả danh sách rỗng, các stage được bổ sung ở task sau.
"""

from __future__ import annotations

from typing import Any


def sections_for(stage: str, cfg: dict[str, Any], status: Any) -> list[str]:
    """Danh sách HTML các phần riêng của trang `stage` (rỗng nếu chưa có nội dung)."""
    return []
