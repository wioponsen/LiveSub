"""Qt 信号总线 / 应用控制器。

负责把 pipeline 的后台线程事件转成 Qt 信号（跨线程安全），
并提供开始/停止、设置变更、会话与导出等面向 UI 的接口。
"""
from __future__ import annotations

import logging

from PySide6.QtCore import QObject, Signal

from .. import config
from .models import SubtitleSegment

log = logging.getLogger(__name__)


class AppController(QObject):
    """UI 与后台管线之间的唯一桥梁。"""

    partial = Signal(object)      # SubtitleSegment（当前句子的中间结果）
    asr_final = Signal(object)    # SubtitleSegment（一句已完成识别，先显示原文；translation 为空）
    final = Signal(object)        # SubtitleSegment（该句翻译完成 / 最终结果，含译文）
    status = Signal(str)          # 人类可读状态文本
    progress = Signal(str)        # 模型加载进度文本
    download_progress = Signal(object)  # 模型下载进度 dict（见 DownloadProgressTracker）
    error = Signal(str)           # 错误文本
    warning = Signal(str)         # 警告文本（不弹窗，只写日志）
    level = Signal(float)         # 音量电平 0..1
    started = Signal()
    stopped = Signal()
    session_changed = Signal(int)  # session id

    def __init__(self, store=None, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self.settings: dict = config.load_settings()
        self.store = store
        self._pipeline = None

    # ---- 设置 -------------------------------------------------------------
    def update_settings(self, **kwargs) -> None:
        self.settings.update(kwargs)
        config.save_settings(self.settings)
        if self._pipeline is not None:
            self._pipeline.apply_settings(dict(self.settings))

    def save_settings(self) -> None:
        config.save_settings(self.settings)

    # ---- 生命周期 ---------------------------------------------------------
    @property
    def running(self) -> bool:
        return self._pipeline is not None and self._pipeline.running

    def start(self, store=None) -> None:
        if self.running:
            return
        from .pipeline import Pipeline

        try:
            pipe = Pipeline(
                settings=dict(self.settings),
                store=store or self.store,
                callbacks=self,
            )
            pipe.start()
            self._pipeline = pipe
        except Exception as exc:
            log.exception("pipeline start failed")
            self._pipeline = None
            self.error.emit(f"启动失败：{exc}")
            self.stopped.emit()

    def stop(self) -> None:
        if self._pipeline is not None:
            self._pipeline.stop()
            self._pipeline = None

    # ---- 录音（手动分段：开始录音 / 结束录音）----------------------------
    @property
    def recording(self) -> bool:
        return self._pipeline is not None and bool(self._pipeline.is_recording)

    def start_recording(self) -> bool:
        return self._pipeline.start_recording() if self._pipeline is not None else False

    def stop_recording(self) -> bool:
        return self._pipeline.stop_recording() if self._pipeline is not None else False

    def record_session_dir(self):
        return self._pipeline.record_session_dir() if self._pipeline is not None else None

    # ---- 模型下载（取消）--------------------------------------------------
    @property
    def downloading(self) -> bool:
        return self._pipeline is not None and bool(getattr(self._pipeline, "is_downloading", False))

    def cancel_download(self) -> bool:
        """取消进行中的模型下载（下载进度条上的 ✕）；同时停止本次「开始」流程。"""
        return self._pipeline.cancel_download() if self._pipeline is not None else False

    # ---- pipeline 回调（在后台线程调用；signal emit 是线程安全的）---------
    def _on_partial(self, seg: SubtitleSegment) -> None:
        self.partial.emit(seg)

    def _on_asr_final(self, seg: SubtitleSegment) -> None:
        self.asr_final.emit(seg)

    def _on_final(self, seg: SubtitleSegment) -> None:
        self.final.emit(seg)

    def _on_status(self, text: str) -> None:
        self.status.emit(text)

    def _on_progress(self, text: str) -> None:
        self.progress.emit(text)

    def _on_download_progress(self, info: dict) -> None:
        self.download_progress.emit(info)

    def _on_error(self, text: str) -> None:
        self.error.emit(text)

    def _on_warn(self, text: str) -> None:
        self.warning.emit(text)

    def _on_level(self, value: float) -> None:
        self.level.emit(value)

    def _on_started(self) -> None:
        self.started.emit()

    def _on_stopped(self) -> None:
        self.stopped.emit()

    def _on_session(self, sid: int) -> None:
        self.session_changed.emit(sid)
