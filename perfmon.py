"""运行时各环节耗时记录。

在 display.py 中导入，每帧调用 record_frame() 记录耗时，
自动滚动保存为 JSON 文件。
"""

from __future__ import annotations

import json
import threading
import time
from collections import deque
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import atexit

# ---------------------------------------------------------------------------
# 配置
# ---------------------------------------------------------------------------

MAX_RECORDS = 500          # 内存中最多保留帧数
AUTO_SAVE_INTERVAL = 30.0  # 自动保存间隔（秒）
OUTPUT_PATH = "perfmon.json"

# ---------------------------------------------------------------------------
# 状态
# ---------------------------------------------------------------------------

_lock = threading.Lock()
_records: deque[dict[str, Any]] = deque(maxlen=MAX_RECORDS)
_session_start: float = 0.0
_frame_count: int = 0
_last_save: float = 0.0
_timer: threading.Timer | None = None


# ---------------------------------------------------------------------------
# 核心 API
# ---------------------------------------------------------------------------

def record_frame(timings: dict[str, Any], chip_results: list[dict[str, Any]] | None = None) -> None:
    """记录一帧的完整耗时，由 recognize_multi_chip_frame 调用。"""
    global _frame_count
    now = time.monotonic()

    entry: dict[str, Any] = {
        "ts": datetime.now(timezone.utc).isoformat(),
        "frame_index": _frame_count,
        **timings,
    }

    # 提取每个芯片的 OCR 耗时
    if chip_results:
        chips_timing = []
        for chip in chip_results:
            ct: dict[str, Any] = {
                "index": chip.get("index"),
                "cached": chip.get("cached", False),
            }
            chip_timings = chip.get("timings", {})
            ct["ocr_wall_ms"] = chip_timings.get("ocr_wall_ms")
            ct["inference_time_ms"] = chip.get("inference_time_ms")
            ct["preprocess_variant"] = chip_timings.get("ocr_preprocess_variant")
            ct["ocr_input_size"] = (
                f"{chip_timings.get('ocr_input_width', '?')}x{chip_timings.get('ocr_input_height', '?')}"
                if "ocr_input_width" in chip_timings
                else None
            )
            chips_timing.append(ct)
        entry["chips"] = chips_timing

    with _lock:
        _records.append(entry)
        _frame_count += 1

    _maybe_auto_save(now)


def get_summary() -> dict[str, Any]:
    """返回当前会话的汇总统计。"""
    with _lock:
        records = list(_records)

    if not records:
        return {"frame_count": 0}

    total_ms = [r["total_ms"] for r in records if "total_ms" in r]
    segment_ms = [r["segment_ms"] for r in records if "segment_ms" in r]
    ocr_ms = [r["ocr_ms"] for r in records if "ocr_ms" in r]
    preview_ms = [r["preview_ms"] for r in records if "preview_ms" in r]
    decode_ms = [r["decode_ms"] for r in records if "decode_ms" in r]
    chip_counts = [len(r.get("chips", [])) for r in records if "chips" in r]
    cache_hits = [r.get("cache_hits", 0) for r in records]

    def stats(values: list[float]) -> dict[str, float]:
        if not values:
            return {}
        s = sorted(values)
        n = len(s)
        return {
            "avg": round(sum(s) / n, 1),
            "min": round(s[0], 1),
            "max": round(s[-1], 1),
            "p50": round(s[n // 2], 1),
            "p95": round(s[int(n * 0.95)], 1) if n >= 20 else round(s[-1], 1),
            "count": n,
        }

    # 芯片级 OCR 耗时
    chip_ocr_wall = []
    chip_inference = []
    variant_counts: dict[str, int] = {}
    for r in records:
        for c in r.get("chips", []):
            if c.get("ocr_wall_ms") is not None:
                chip_ocr_wall.append(c["ocr_wall_ms"])
            if c.get("inference_time_ms") is not None:
                chip_inference.append(c["inference_time_ms"])
            v = c.get("preprocess_variant")
            if v:
                variant_counts[v] = variant_counts.get(v, 0) + 1

    return {
        "session_seconds": round(time.monotonic() - _session_start, 1),
        "frame_count": _frame_count,
        "frames_in_buffer": len(records),
        "total_ms": stats(total_ms),
        "segment_ms": stats(segment_ms),
        "ocr_ms": stats(ocr_ms),
        "preview_ms": stats(preview_ms),
        "decode_ms": stats(decode_ms),
        "chip_ocr_wall_ms": stats(chip_ocr_wall),
        "chip_inference_ms": stats(chip_inference),
        "chip_count_avg": round(sum(chip_counts) / max(len(chip_counts), 1), 1),
        "cache_hit_total": sum(cache_hits),
        "variant_distribution": variant_counts,
    }


# ---------------------------------------------------------------------------
# 持久化
# ---------------------------------------------------------------------------

def save(path: str = OUTPUT_PATH) -> Path:
    """保存当前记录和汇总到 JSON。"""
    output = Path(path)
    data = {
        "saved_at": datetime.now(timezone.utc).isoformat(),
        "summary": get_summary(),
        "records": list(_records),
    }
    with output.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    return output


def _maybe_auto_save(now: float) -> None:
    global _last_save
    if now - _last_save < AUTO_SAVE_INTERVAL:
        return
    _last_save = now
    try:
        save()
    except OSError:
        pass


# ---------------------------------------------------------------------------
# 生命周期
# ---------------------------------------------------------------------------

def start() -> None:
    """启动记录器，在 display.py 初始化时调用。"""
    global _session_start, _last_save
    _session_start = time.monotonic()
    _last_save = _session_start
    atexit.register(_shutdown)


def _shutdown() -> None:
    """进程退出时保存。"""
    try:
        path = save()
        print(f"[perfmon] 最终保存: {path}")
    except OSError as e:
        print(f"[perfmon] 保存失败: {e}")
