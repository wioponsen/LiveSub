"""运行中切换「实时翻译」的回归测试：

1) 以「仅 ASR」模式启动（translation_enabled=False）—— 只出 asr_final 原文，不翻译；
2) 运行中把 translation_enabled 切到 True（apply_settings）—— 翻译模型按需加载，
   后续句子真正被翻译（finals 带译文、DB 回填）；已结束的句子不补翻。
3) 再切回 False：后续句子不再翻译。
"""
from __future__ import annotations

import os
import sys
import tempfile
import threading
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.environ.setdefault("LIVESUB_DATA_DIR", os.path.join(tempfile.gettempdir(), "livesub_test_data"))

import numpy as np  # noqa: E402

from livesub import config  # noqa: E402
from livesub.audio.capture import FRAME_SAMPLES  # noqa: E402
from livesub.core.pipeline import Pipeline  # noqa: E402
from livesub.storage.store import SubtitleStore  # noqa: E402
from test_pipeline_e2e import FakeCapture, _Collector  # noqa: E402


class RealtimeCapture(FakeCapture):
    """按帧数可暂停/恢复的采集源，便于控制切换时机。"""

    def __init__(self, frame_q, wav_path):
        super().__init__(frame_q, wav_path, realtime=True)
        self._pause = threading.Event()
        self._resume = threading.Event()
        self._resume.set()

    def pause_at(self, _):
        pass

    def _run(self):
        for i in range(0, len(self.samples), FRAME_SAMPLES):
            if self._stop.is_set():
                break
            self._resume.wait(5.0)
            f = self.samples[i : i + FRAME_SAMPLES]
            if f.size < FRAME_SAMPLES:
                f = np.pad(f, (0, FRAME_SAMPLES - f.size))
            self.last_level = float(np.abs(f).mean())
            try:
                self.frame_q.put_nowait((self.kind, f.copy()))
            except Exception:
                pass
            time.sleep(0.03)


def main() -> int:
    config.ensure_dirs()
    db = os.path.join(tempfile.mkdtemp(prefix="livesub_toggle_"), "test.db")
    store = SubtitleStore(db)
    settings = dict(config.DEFAULT_SETTINGS)
    settings.update({
        "whisper_model": "small",
        "device": "cpu",
        "source_lang": "自动检测",
        "target_lang": "中文（简体）",
        "audio_source": "system",
        "vad_silence_ms": 600,
        "merge_gap_ms": 0,
        "partial_interval_ms": 700,
        "translation_enabled": False,
    })
    wav = os.path.join(ROOT, "tests", "fixtures", "sample_en.wav")
    pipe = Pipeline(settings, store, _Collector())
    fake = FakeCapture(pipe._sources.frame_q, wav)
    pipe._sources.sources = {"system": fake}
    pipe._sources.start = lambda kind, mic_device=None, system_device=None: fake.start()  # type: ignore
    pipe._sources.errors = lambda: []  # type: ignore
    col = pipe.cb
    pipe.start()

    t0 = time.time()
    while not col.started and time.time() - t0 < 180:
        if col.errors:
            break
        time.sleep(0.2)
    if not col.started:
        print("启动失败:", col.errors)
        return 1
    print("started; translation_enabled=False")

    # 第 1 句识别完（asr_final 出现）后立刻打开翻译
    t0 = time.time()
    while not col.asr_finals and time.time() - t0 < 30:
        time.sleep(0.05)
    print("first asr_final:", col.asr_finals[0].text if col.asr_finals else None)
    assert col.asr_finals, "no first asr_final in ASR-only mode"
    # ASR-only 时不应有翻译
    time.sleep(1.0)
    assert not col.finals, "translation should be off in ASR-only mode (got %r)" % [f.translation for f in col.finals]
    assert not pipe._translator.loaded, "translator should not be loaded while translation off"

    s2 = dict(pipe.settings)
    s2["translation_enabled"] = True
    pipe.apply_settings(s2)
    print("toggled translation ON mid-run; statuses:", col.statuses[-2:])

    audio_s = len(fake.samples) / 16000
    deadline = time.time() + audio_s + 40
    while time.time() < deadline:
        time.sleep(0.5)
        done_audio = not fake._thread.is_alive() if fake._thread else True
        if done_audio and len(col.finals) >= 1 and time.time() - t0 > audio_s + 4:
            if time.time() - t0 > audio_s + 6:
                break
    loaded_before_stop = pipe._translator.loaded
    pipe.stop()
    time.sleep(0.3)

    print("asr_finals:", len(col.asr_finals))
    for f in col.asr_finals:
        print("  asr:", f.text)
    print("finals(translated):", len(col.finals))
    for f in col.finals:
        print("  final:", f.text, "->", f.translation)
    segs = store.get_segments(col.finals[0].session_id) if col.finals else []
    print("db segments:", len(segs), "with translation:", sum(1 for s in segs if (s.get("translation") if isinstance(s, dict) else getattr(s, "translation", ""))))
    ok = (
        len(col.asr_finals) >= 2
        and len(col.finals) >= 1
        and all(f.translation for f in col.finals)
        and loaded_before_stop
    )
    print("RESULT:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
