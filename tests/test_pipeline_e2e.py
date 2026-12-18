"""Pipeline 的离线回归测试：用合成语音模拟 16k 帧流，验证
VAD 断句 → ASR → 翻译 → SQLite → 导出 全链路。

运行：python tests/test_pipeline_e2e.py [wav路径] [whisper模型]
默认使用 tests/fixtures/sample_en.wav（英文、含中间有停顿）。
"""
from __future__ import annotations

import os
import sys
import tempfile
import time
import wave

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

# 必须在导入 livesub 之前设置数据目录
os.environ.setdefault("LIVESUB_DATA_DIR", os.path.join(tempfile.gettempdir(), "livesub_test_data"))

from livesub import config  # noqa: E402
from livesub.audio.capture import FRAME_SAMPLES, resample_linear  # noqa: E402
from livesub.core.bus import AppController  # noqa: E402
from livesub.core.pipeline import Pipeline  # noqa: E402
from livesub.storage.store import SubtitleStore  # noqa: E402


class FakeCapture:
    """以实时节拍（30ms/帧）把 wav 流喂进 frame_q，替代真实音频设备。"""

    def __init__(self, frame_q, wav_path: str, realtime: bool = True) -> None:
        self.frame_q = frame_q
        self.samples = self._load(wav_path)
        self.realtime = realtime
        self.kind = "system"
        self.error = None
        self.last_level = 0.0
        import threading

        self._stop = threading.Event()
        self._thread = None

    @staticmethod
    def _load(path: str) -> np.ndarray:
        wf = wave.open(path, "rb")
        raw = wf.readframes(wf.getnframes())
        sr = wf.getframerate()
        ch = wf.getnchannels()
        dtype = {1: np.int8, 2: np.int16, 4: np.int32}.get(wf.getsampwidth(), np.int16)
        a = np.frombuffer(raw, dtype=dtype).astype(np.float32)
        if dtype == np.int16:
            a /= 32768.0
        elif dtype == np.int32:
            a /= 2147483648.0
        if ch > 1:
            a = a.reshape(-1, ch).mean(axis=1)
        return resample_linear(a, sr, 16000)

    def start(self) -> None:
        import threading

        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self) -> None:
        interval = 0.03 if self.realtime else 0.0
        for i in range(0, len(self.samples), FRAME_SAMPLES):
            if self._stop.is_set():
                break
            f = self.samples[i : i + FRAME_SAMPLES]
            if f.size < FRAME_SAMPLES:
                f = np.pad(f, (0, FRAME_SAMPLES - f.size))
            self.last_level = float(np.abs(f).mean())
            try:
                self.frame_q.put_nowait((self.kind, f.copy()))
            except Exception:
                pass
            if interval:
                time.sleep(interval)

    def stop(self) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=2)


class _Collector:
    """替代 AppController 的回调接收器：收集字幕与状态。"""

    def __init__(self) -> None:
        self.partials = []
        self.asr_finals = []
        self.finals = []
        self.statuses = []
        self.errors = []
        self.started = False
        self.stopped = False

    def _on_partial(self, seg):
        self.partials.append(seg)

    def _on_asr_final(self, seg):
        self.asr_finals.append(seg)

    def _on_final(self, seg):
        self.finals.append(seg)

    def _on_status(self, text):
        self.statuses.append(text)
        print("  [status]", text)

    def _on_progress(self, text):
        print("  [progress]", text)

    def _on_error(self, text):
        self.errors.append(text)
        print("  [error]", text)

    def _on_level(self, value):
        pass

    def _on_started(self):
        self.started = True

    def _on_stopped(self):
        self.stopped = True

    def _on_session(self, sid):
        print("  [session]", sid)


def run_e2e(wav_path: str, whisper_model: str = "small", device: str = "cpu") -> int:
    config.ensure_dirs()
    db = os.path.join(tempfile.mkdtemp(prefix="livesub_e2e_"), "test.db")
    store = SubtitleStore(db)
    settings = dict(config.DEFAULT_SETTINGS)
    settings.update({
        "whisper_model": whisper_model,
        "device": device,
        "source_lang": "自动检测",
        "target_lang": "中文（简体）",
        "audio_source": "system",
        "vad_silence_ms": 600,
        "merge_gap_ms": 0,
        "partial_interval_ms": 700,
    })

    # 避免 Pipeline 启动时尝试真实音频采集：构造后替换 _sources
    pipe = Pipeline(settings, store, _Collector())
    fake = FakeCapture(pipe._sources.frame_q, wav_path)
    # 等模型加载完成后再开始喂帧（模拟采集源在 pipeline 就绪后启动）
    _orig_sources_start = pipe._sources.start

    def _delayed_start(kind, mic_device=None, system_device=None):
        fake.start()

    pipe._sources.sources = {"system": fake}
    pipe._sources.start = _delayed_start  # type: ignore
    pipe._sources.errors = lambda: []  # type: ignore

    collector = pipe.cb
    pipe.start()
    # 等启动完成
    t0 = time.time()
    while not collector.started and time.time() - t0 < 180:
        if collector.errors:
            break
        time.sleep(0.2)
    t_started = time.time()
    # 等音频播放完（fake 线程结束）+ 最后一句收尾（静音 600ms）+ 识别翻译完成
    audio_s = len(fake.samples) / 16000
    deadline = time.time() + audio_s + 40
    while time.time() < deadline:
        time.sleep(0.5)
        done_audio = not fake._thread.is_alive() if fake._thread else True
        if done_audio and time.time() - t_started > audio_s + 4 and collector.finals:
            # 给最后一句留出收尾时间
            if time.time() - t_started > audio_s + 6:
                break
    pipe.stop()
    time.sleep(0.3)

    print("\n=== 部分结果 ===")
    for p in collector.partials[:12]:
        print("  partial:", p.text[:80])
    print("\n=== ASR 完成（原文先到） ===")
    for f in collector.asr_finals:
        print(f"  asr_final [{f.t_start:.2f}-{f.t_end:.2f}] id={f.seg_id} : {f.text}  (translation='{f.translation}')")
    print("\n=== 最终结果（翻译完成） ===")
    for f in collector.finals:
        print(f"  final [{f.t_start:.2f}-{f.t_end:.2f}] {f.language}: {f.text}")
        print(f"        -> {f.translation}")
    print("\n=== 数据库/导出 ===")
    segs = store.get_segments(collector.finals[0].session_id) if collector.finals else []
    print("  db segments:", len(segs))
    from livesub.storage.store import export_srt

    srt = export_srt(segs)
    print("  srt sample:", srt[:200].replace("\n", " | "))
    store.close()

    # ASR final 必须先于翻译结果到达（asr_final 时 translation 为空）
    ok = (
        bool(collector.finals)
        and all(f.translation for f in collector.finals)
        and len(segs) == len(collector.finals)
        and len(collector.asr_finals) == len(collector.finals)
        and all(not f.translation for f in collector.asr_finals)
    )
    print("\nRESULT:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    wav = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "tests", "fixtures", "sample_en.wav")
    model = sys.argv[2] if len(sys.argv) > 2 else os.environ.get("LIVESUB_TEST_MODEL", "small")
    raise SystemExit(run_e2e(wav, model))
