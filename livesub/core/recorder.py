"""会话录音：把采集到的 16k 单声道 float32 帧按来源写成 16-bit PCM WAV。

设计要点：
- 热挂在音频帧出口（每帧先喂 recorder 再入 frame_q），不干扰 VAD/ASR；
- 每个来源一个 WAV 文件（system / mic 各自独立，不混音 → 可按来源分轨，也可后混音）；
- 写文件在独立线程完成（有界队列，磁盘慢时丢帧并计数，不阻塞采集）；
- WAV 头在关闭时回填长度；所有时间戳与字幕共用同一时间基准（会话开始时刻 _t0）。
"""
from __future__ import annotations

import logging
import queue
import threading
import time
import wave
from pathlib import Path

import numpy as np

log = logging.getLogger(__name__)

SAMPLE_RATE = 16000

# WAV 头里的长度字段未知时用 0，关闭时回填
_PCM_MAX = 0xFFFFFFFF


def _f32_to_i16(frame: np.ndarray) -> bytes:
    """float32 单声道 [-1,1] → int16 little-endian PCM 字节。"""
    a = np.asarray(frame, dtype=np.float32)
    a = np.clip(a, -1.0, 1.0)
    return (a * 32767.0).astype("<i2").tobytes()


def _write_wav_16k_mono(path: str | Path, pcm: bytes) -> None:
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(SAMPLE_RATE)
        wf.writeframes(pcm)


def merge_to_mono(sources: list[Path], dst: Path | None = None) -> Path:
    """把多个同格式（16k mono 16bit）WAV 按样本求和（截断到最长的长度）后写成单文件。

    用于「把双来源录音转成单声道混音文件」。不修改源文件。
    """
    if not sources:
        raise ValueError("没有可合并的录音文件")
    streams = []
    try:
        for p in sources:
            wf = wave.open(str(p), "rb")
            streams.append(wf)
        params = streams[0].getparams()
        for wf in streams:
            if wf.getnchannels() != 1 or wf.getsampwidth() != 2 or wf.getframerate() != SAMPLE_RATE:
                raise ValueError(f"不支持的 WAV 格式：{wf.getpath()}")
        n = max(wf.getnframes() for wf in streams)
        out = np.zeros(n, dtype=np.float32)
        for wf in streams:
            raw = wf.readframes(wf.getnframes())
            if raw:
                a = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
                out[: a.size] += a
        out = np.clip(out, -1.0, 1.0)
        if dst is None:
            dst = Path(sources[0]).with_name("audio_mix.wav")
        dst = Path(dst)
        pcm = (out * 32767.0).astype("<i2").tobytes()
        _write_wav_16k_mono(dst, pcm)
        return dst
    finally:
        for wf in streams:
            try:
                wf.close()
            except Exception:
                pass


class AudioRecorder:
    """按来源分别写 WAV 的会话录音器（多来源共用时间轴）。

    时间轴以「开始录音后的墙钟秒数 × 16000」为采样坐标：
    - 每帧 feed() 时记录它的单调时钟时刻；写线程按 (t - t0) 计算它应处的采样位置，
      若某来源中途才出现/中途停止，自动在对应位置补静音（文件长度始终=录音总时长）。
    - 这样 system / mic 两路并发采集时不会把时间轴累加两次，且与字幕的 t_start
      （同样相对采集启动时刻）对齐。
    - stop() 关闭文件并把每个文件补齐到录音总时长。
    """

    def __init__(self, record_dir: str | Path, session_dir: str | Path | None = None,
                 start_ts: float | None = None) -> None:
        self.record_dir = Path(record_dir)
        self.session_dir = Path(session_dir) if session_dir else self.record_dir
        self.session_dir.mkdir(parents=True, exist_ok=True)
        self.start_ts = float(start_ts) if start_ts is not None else time.time()
        self._mono0 = time.monotonic()
        self._q: "queue.Queue[tuple[str, float, np.ndarray] | None]" = queue.Queue(maxsize=4000)
        self._stop_evt = threading.Event()
        self._thread: threading.Thread | None = None
        self._files: dict[str, Path] = {}
        self._written: dict[str, int] = {}     # 来源 -> 已写采样数（含补的静音）
        self._dropped = 0
        self._ended = False
        self._thread = threading.Thread(target=self._run, daemon=True, name="recorder-writer")
        self._thread.start()

    def feed(self, source: str, frame: np.ndarray) -> None:
        """采集线程调用：非阻塞，队列满则丢帧并计数。"""
        if self._stop_evt.is_set() or frame is None or frame.size == 0:
            return
        try:
            self._q.put_nowait((source, time.monotonic(), frame))
        except queue.Full:
            self._dropped += 1

    def _path_for(self, source: str) -> Path:
        p = self._files.get(source)
        if p is None:
            p = self.session_dir / f"audio_{source}.wav"
            self._files[source] = p
            self._written[source] = 0
        return p

    def _run(self) -> None:
        writers: dict[str, wave.Wave_write] = {}
        # 每个来源已写入到时间轴上的采样位置（从 0 开始连续写）
        try:
            while True:
                try:
                    item = self._q.get(timeout=0.2)
                except queue.Empty:
                    if self._stop_evt.is_set():
                        break
                    continue
                if item is None:
                    break
                source, t, frame = item
                wf = writers.get(source)
                if wf is None:
                    path = self._path_for(source)
                    wf = wave.open(str(path), "wb")
                    wf.setnchannels(1)
                    wf.setsampwidth(2)
                    wf.setframerate(SAMPLE_RATE)
                    writers[source] = wf
                # 该帧在时间轴上的位置 = (t - mono0) * SR
                pos = int(round((t - self._mono0) * SAMPLE_RATE))
                written = self._written.get(source, 0)
                if pos > written:
                    pad = pos - written
                    wf.writeframes(b"\x00" * pad * 2)
                    written = pos
                elif pos < written - SAMPLE_RATE:  # 时钟抖动/迟到帧：直接接在末尾，避免回退
                    written = self._written.get(source, 0)
                wf.writeframes(_f32_to_i16(frame))
                self._written[source] = written + int(frame.size)
        except Exception:
            log.exception("录音写入线程异常")
        finally:
            # 统一总长度 = 各来源写入到的最大时间轴位置（最后一帧的结束处）；
            # 不用 stop() 时刻——采集可能早已停止（音频结束后用户过一会儿才点「停止」）。
            total = max(self._written.values(), default=0)
            for source, wf in writers.items():
                written = self._written.get(source, 0)
                if total > written:
                    wf.writeframes(b"\x00" * (total - written) * 2)
                    self._written[source] = total
            for wf in writers.values():
                try:
                    wf.close()
                except Exception:
                    pass
            self._ended = True

    def stop(self, timeout: float = 5.0) -> dict:
        if self._stop_evt.is_set():
            return self.info()
        self._stop_evt.set()
        try:
            self._q.put_nowait(None)
        except queue.Full:
            pass
        if self._thread is not None:
            self._thread.join(timeout=timeout)
        return self.info()

    def info(self) -> dict:
        """返回已写入的录音文件与时长（秒）。"""
        files: list[str] = []
        seconds = 0.0
        for source, p in self._files.items():
            if p.exists():
                files.append(p.name)
            n = self._written.get(source, 0)
            seconds = max(seconds, n / SAMPLE_RATE)
        return {
            "dir": str(self.session_dir),
            "files": sorted(files),
            "seconds": round(seconds, 3),
            "start_ts": self.start_ts,
            "dropped": self._dropped,
        }


def new_session_dir(record_dir: str | Path, session_id: int | None = None) -> Path:
    """生成一次录音的目录：<record_dir>/<YYYY-MM-DD_HHMMSS>_[s<id>]/"""
    base = Path(record_dir)
    stamp = time.strftime("%Y-%m-%d_%H%M%S")
    suffix = f"_s{session_id}" if session_id else ""
    d = base / f"{stamp}{suffix}"
    d.mkdir(parents=True, exist_ok=True)
    return d
