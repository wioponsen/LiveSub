"""核心数据结构（不依赖 Qt，便于测试）。"""
from __future__ import annotations

import time
from dataclasses import dataclass, field


@dataclass
class SubtitleSegment:
    """一条字幕（部分结果或最终结果）。"""

    text: str = ""                                     # 原文
    translation: str = ""                              # 译文
    language: str = ""                                 # Whisper 语言代码
    source: str = "system"                             # system | mic
    is_final: bool = False
    seg_id: int = 0                                    # 最终结果的数据库 id（0 = 未落库）
    t_start: float | None = None                       # 相对会话开始的秒数（导出/SRT 用）
    t_end: float | None = None
    ts: float | None = None                            # 系统时间（Unix 时间戳，秒）
    session_id: int = 0
    extra: dict = field(default_factory=dict)

    def as_dict(self) -> dict:
        return {
            "text": self.text,
            "translation": self.translation,
            "language": self.language,
            "source": self.source,
            "is_final": self.is_final,
            "id": self.seg_id,
            "t_start": self.t_start,
            "t_end": self.t_end,
            "ts": self.ts,
            "session_id": self.session_id,
        }


def now() -> float:
    """单调时钟，用于分段计时（避免系统时间调整影响）。"""
    return time.monotonic()
