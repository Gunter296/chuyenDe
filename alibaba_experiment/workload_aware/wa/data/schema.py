"""Tên cột và trạng thái header của 6 file CSV gốc (Spec §2)."""

from __future__ import annotations

# Tên cột theo thứ tự trong file. Với file không header, đây là tên gán qua `names=`;
# với file có header, đây là header thực tế (dùng để kiểm tra usecols).
SCHEMAS: dict[str, list[str]] = {
    "machine_usage_bigger": [
        "machine_id", "time_stamp", "cpu_util_percent", "mem_util_percent",
        "mem_gps", "mkpi", "net_in", "net_out", "disk_io_percent",
    ],
    "container_usage": [
        "container_id", "machine_id", "time_stamp", "cpu_util_percent", "mem_util_percent",
        "cpi", "mem_gps", "mpki", "net_in", "net_out", "disk_io_percent",
    ],
    "container_meta": [
        "container_id", "machine_id", "time_stamp", "app_du", "status",
        "cpu_request", "cpu_limit", "mem_size",
    ],
    "batch_instance": [
        "instance_name", "task_name", "job_name", "task_type", "status", "start_time",
        "end_time", "machine_id", "seq_no", "total_seq_no", "cpu_avg", "cpu_max",
        "mem_avg", "mem_max",
    ],
    "batch_task": [
        "task_name", "instance_num", "job_name", "task_type", "status", "start_time",
        "end_time", "plan_cpu", "plan_mem",
    ],
    "machine_meta": [
        "machine_id", "time_stamp", "failure_domain_1", "failure_domain_2",
        "cpu_num", "mem_size", "status",
    ],
}  # fmt: skip

# File có dòng header hay không (Spec §2): 3 file không header là
# container_meta, batch_task, machine_meta.
HAS_HEADER: dict[str, bool] = {
    "machine_usage_bigger": True,
    "container_usage": True,
    "container_meta": False,
    "batch_instance": True,
    "batch_task": False,
    "machine_meta": False,
}
