"""音频采集：系统声音（WASAPI loopback）与麦克风。

输出统一为 16kHz 单声道 float32（范围 [-1, 1]），以 30ms（480 采样）帧为单位
通过回调交给上层。
"""
from __future__ import annotations

import queue
import threading
import time
from dataclasses import dataclass
from typing import Callable

import numpy as np

SAMPLE_RATE = 16000
FRAME_SAMPLES = 480  # 30ms
FRAME_MS = 30


def _to_mono_f32(data: np.ndarray) -> np.ndarray:
    """任意 dtype/通道的音频 -> float32 单声道 [-1,1]。

    data 可能是 (frames, channels) 的二维数组，也可能是 PyAudio 读出的
    一维交织数组（需由调用方按 channels 先 reshape）。
    """
    arr = np.asarray(data)
    if arr.ndim > 1:
        arr = arr.mean(axis=1)
    if arr.dtype == np.int16:
        return arr.astype(np.float32) / 32768.0
    if arr.dtype == np.int32:
        return arr.astype(np.float32) / 2147483648.0
    if arr.dtype == np.uint8:
        return (arr.astype(np.float32) - 128.0) / 128.0
    return arr.astype(np.float32)


def downmix_interleaved(samples: np.ndarray, channels: int) -> np.ndarray:
    """把一维交织样本（LRLR…）按声道数下混为单声道。"""
    if channels <= 1:
        return np.asarray(samples, dtype=np.float32)
    n = samples.size // channels
    if n <= 0:
        return np.zeros(0, dtype=np.float32)
    frames = np.asarray(samples[: n * channels], dtype=np.float32).reshape(n, channels)
    return frames.mean(axis=1)


def resample_linear(x: np.ndarray, src_rate: int, dst_rate: int) -> np.ndarray:
    """线性插值重采样（语音够用，速度快）。"""
    if src_rate == dst_rate or x.size == 0:
        return x.astype(np.float32, copy=False)
    n_out = int(round(x.size * dst_rate / src_rate))
    if n_out <= 0:
        return np.zeros(0, dtype=np.float32)
    xp = np.linspace(0.0, 1.0, x.size, endpoint=False)
    xq = np.linspace(0.0, 1.0, n_out, endpoint=False)
    return np.interp(xq, xp, x).astype(np.float32)


@dataclass
class AudioDevice:
    name: str
    sample_rate: int = SAMPLE_RATE
    channels: int = 1


def list_microphones() -> list[str]:
    try:
        import sounddevice as sd

        devices = sd.query_devices()
        out = []
        for d in devices:
            if d.get("max_input_channels", 0) > 0:
                out.append(d["name"])
        return out
    except Exception:
        return []


class FrameSource:
    """单个音频源的基类：产生 16k 单声道 float32 的 30ms 帧到 frame_q。"""

    kind: str = "base"

    def __init__(self, frame_q: "queue.Queue[tuple[str, np.ndarray]]",
                 recorder=None) -> None:
        self.frame_q = frame_q
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.last_level: float = 0.0
        self.error: str | None = None
        # 可选录音回调：feed(source, frame)（在采集线程里非阻塞调用）
        self.recorder = recorder

    def start(self) -> None:
        self._stop.clear()
        self._thread = threading.Thread(target=self._run_guarded, daemon=True, name=f"capture-{self.kind}")
        self._thread.start()

    def _run_guarded(self) -> None:
        try:
            self._run()
        except Exception as exc:  # 采集失败要把原因带出来
            self.error = str(exc)

    def _run(self) -> None:
        raise NotImplementedError

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None

    def _emit(self, frames: list[np.ndarray]) -> None:
        """把 30ms 帧连同来源标记（system/mic）放入共享队列；同时旁路喂给录音器。"""
        for f in frames:
            if f.size == 0:
                continue
            self.last_level = float(np.abs(f).mean())
            rec = self.recorder
            if rec is not None:
                try:
                    rec(self.kind, f)
                except Exception:
                    pass
            try:
                self.frame_q.put_nowait((self.kind, f))
            except queue.Full:
                pass


class SystemAudioSource(FrameSource):
    """Windows 系统声音采集（WASAPI loopback）。

    优先用 PyAudioWPatch（一次拿到完整设备列表与 loopback 流），
    无该包时尝试 soundcard。输出 16k 单声道。
    """

    kind = "system"

    def _run(self) -> None:
        try:
            self._run_pyaudiowpatch()
        except ImportError:
            self._run_soundcard()

    # -- PyAudioWPatch ------------------------------------------------------
    def _run_pyaudiowpatch(self) -> None:
        import pyaudiowpatch as pyaudio

        pa = pyaudio.PyAudio()
        stream = None
        try:
            wasapi = pa.get_host_api_info_by_type(pyaudio.paWASAPI)
            default_out = pa.get_device_info_by_index(wasapi["defaultOutputDevice"])
            if default_out.get("isLoopbackDevice"):
                loop = default_out
            else:
                loop = None
                for dev in pa.get_loopback_device_info_generator():
                    if default_out["name"] in dev["name"]:
                        loop = dev
                        break
                if loop is None:
                    raise RuntimeError("未找到可用的 WASAPI loopback 输出设备")
            in_rate = int(loop["defaultSampleRate"])
            in_ch = max(1, int(loop["maxInputChannels"]))
            frame_in = int(in_rate * FRAME_MS / 1000)

            stream = pa.open(
                format=pyaudio.paFloat32,
                channels=in_ch,
                rate=in_rate,
                frames_per_buffer=frame_in,
                input=True,
                input_device_index=int(loop["index"]),
            )
            carry = np.zeros(0, dtype=np.float32)
            while not self._stop.is_set():
                raw = stream.read(frame_in, exception_on_overflow=False)
                # PyAudio 以 float32 返回的是【交织】样本：1D 数组，长度=帧数*声道数。
                # 必须先按 in_ch 下混为单声道，否则把左右声道当连续样本 → 时长翻倍、
                # 内容错位、VAD 切碎（曾导致“只能识别短词/长句只说一半”）。
                samples = np.frombuffer(raw, dtype=np.float32)
                chunk = downmix_interleaved(samples, in_ch)
                carry = np.concatenate([carry, resample_linear(chunk, in_rate, SAMPLE_RATE)])
                out_frames = []
                while carry.size >= FRAME_SAMPLES:
                    out_frames.append(carry[:FRAME_SAMPLES].copy())
                    carry = carry[FRAME_SAMPLES:]
                self._emit(out_frames)
        finally:
            if stream is not None:
                try:
                    stream.stop_stream()
                    stream.close()
                except Exception:
                    pass
            try:
                pa.terminate()
            except Exception:
                pass

    # -- soundcard 备用 -----------------------------------------------------
    def _run_soundcard(self) -> None:
        import soundcard as sc

        mic = sc.get_microphone(id=str(sc.default_speaker().name), include_loopback=True)
        with mic.recorder(samplerate=SAMPLE_RATE, channels=1, blocksize=FRAME_SAMPLES) as rec:
            while not self._stop.is_set():
                data = rec.record(numframes=FRAME_SAMPLES)
                frame = _to_mono_f32(data)
                if frame.size < FRAME_SAMPLES:
                    frame = np.pad(frame, (0, FRAME_SAMPLES - frame.size))
                self._emit([frame[:FRAME_SAMPLES]])

    # -- 可选指定设备 -------------------------------------------------------
    def list_outputs(self) -> list[str]:
        try:
            import pyaudiowpatch as pyaudio

            pa = pyaudio.PyAudio()
            try:
                names = [d["name"] for d in pa.get_loopback_device_info_generator()]
            finally:
                pa.terminate()
            return names
        except Exception:
            return []


class MicrophoneSource(FrameSource):
    """麦克风采集：sounddevice 以原生采样率读入，重采样到 16k。"""

    kind = "mic"

    def __init__(self, frame_q: "queue.Queue[tuple[str, np.ndarray]]", device: str | int | None = None,
                 recorder=None) -> None:
        super().__init__(frame_q, recorder=recorder)
        self.device = device

    def _run(self) -> None:
        import sounddevice as sd

        info = sd.query_devices(self.device, kind="input")
        in_rate = int(info.get("default_samplerate") or SAMPLE_RATE)
        channels = min(1, int(info.get("max_input_channels") or 1)) or 1
        block = int(in_rate * FRAME_MS / 1000)
        try:
            sd.check_input_settings(device=self.device, samplerate=in_rate, channels=channels)
        except Exception:
            channels = 1

        q: "queue.Queue[np.ndarray]" = queue.Queue(maxsize=200)

        def callback(indata, frames, time_info, status):  # noqa: ARG001
            try:
                q.put_nowait(indata.copy())
            except queue.Full:
                pass

        with sd.InputStream(
            device=self.device,
            samplerate=in_rate,
            channels=channels,
            blocksize=block,
            dtype="float32",
            callback=callback,
        ):
            carry = np.zeros(0, dtype=np.float32)
            while not self._stop.is_set():
                try:
                    data = q.get(timeout=0.2)
                except queue.Empty:
                    continue
                chunk = _to_mono_f32(data)
                carry = np.concatenate([carry, resample_linear(chunk, in_rate, SAMPLE_RATE)])
                out_frames = []
                while carry.size >= FRAME_SAMPLES:
                    out_frames.append(carry[:FRAME_SAMPLES].copy())
                    carry = carry[FRAME_SAMPLES:]
                self._emit(out_frames)


class AudioSources:
    """管理一个或多个采集源，统一输出到一个帧队列。"""

    def __init__(self) -> None:
        self.frame_q: "queue.Queue[tuple[str, np.ndarray]]" = queue.Queue(maxsize=400)
        self.sources: dict[str, FrameSource] = {}
        # 录音回调（frame 出口旁路）；None = 不录音
        self._recorder = None

    def set_recorder(self, recorder) -> None:
        """设置/取消录音回调（对所有当前及后续采集源生效）。"""
        self._recorder = recorder
        for src in self.sources.values():
            src.recorder = recorder

    def _make_source(self, k: str, mic_device: str | int | None) -> FrameSource:
        if k == "system":
            return SystemAudioSource(self.frame_q, recorder=self._recorder)
        return MicrophoneSource(self.frame_q, device=mic_device, recorder=self._recorder)

    def start(self, kind: str, mic_device: str | int | None = None) -> None:
        self.stop()
        # 清空残留
        while not self.frame_q.empty():
            try:
                self.frame_q.get_nowait()
            except queue.Empty:
                break
        wanted = {"system": ["system"], "mic": ["mic"], "both": ["system", "mic"]}.get(kind, ["system"])
        for k in wanted:
            src = self._make_source(k, mic_device)
            self.sources[k] = src
            src.start()

    def reconfigure(self, kind: str, mic_device: str | int | None = None) -> list[str]:
        """运行中热切换采集源（不重建帧队列，VAD/识别线程不受影响）。

        只增删/替换发生变化的来源：例如 system→both 只新增 mic；mic→system 只停 mic。
        返回新启动来源的报错列表（空=正常）。
        """
        wanted = {"system": ["system"], "mic": ["mic"], "both": ["system", "mic"]}.get(kind, ["system"])
        # 先停掉不再需要的来源
        for k in list(self.sources.keys()):
            if k not in wanted:
                try:
                    self.sources[k].stop()
                except Exception:
                    pass
                self.sources.pop(k, None)
        for k in wanted:
            if k == "system":
                if "system" in self.sources:
                    continue
                src = self._make_source("system", mic_device)
            else:
                cur = self.sources.get("mic")
                if cur is not None and getattr(cur, "device", None) == mic_device:
                    continue
                if cur is not None:
                    try:
                        cur.stop()
                    except Exception:
                        pass
                src = self._make_source("mic", mic_device)
            self.sources[k] = src
            src.start()
        if self.sources:
            time.sleep(0.3)
        return self.errors()

    def stop(self) -> None:
        for src in self.sources.values():
            try:
                src.stop()
            except Exception:
                pass
        self.sources.clear()

    def errors(self) -> list[str]:
        return [f"{k}: {s.error}" for k, s in self.sources.items() if s.error]

    def level(self) -> float:
        if not self.sources:
            return 0.0
        return max((s.last_level for s in self.sources.values()), default=0.0)
