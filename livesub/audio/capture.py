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


def _sd_audio_devices() -> list[dict]:
    """枚举 sounddevice 的全部输入设备（每条保留 hostapi 与 name），供列表显示与按名/按索引打开。"""
    try:
        import sounddevice as sd

        devices = list(sd.query_devices())
        try:
            hostapis = list(sd.query_hostapis())
        except Exception:
            hostapis = []
        out: list[dict] = []
        for idx, d in enumerate(devices):
            if int(d.get("max_input_channels", 0) or 0) <= 0:
                continue
            name = str(d.get("name", "") or "").strip()
            if not name:
                continue
            try:
                api_name = str(hostapis[int(d.get("hostapi", -1))].get("name", "") or "")
            except Exception:
                api_name = ""
            out.append({
                "index": int(idx),
                "name": name,
                "hostapi": api_name,
                "is_wasapi": "WASAPI" in api_name.upper(),
                "channels": int(d.get("max_input_channels", 0) or 0),
                "sample_rate": int(d.get("default_samplerate") or SAMPLE_RATE),
            })
        return out
    except Exception:
        return []


def mic_device_key(dev: dict) -> str:
    """输入设备在下拉/设置中的唯一键：设备名 + 主机 API（同名设备在 WASAPI/MME 下各有一条）。"""
    return f"{dev['name']}|{dev['hostapi']}"


def list_microphone_devices() -> list[dict]:
    """枚举麦克风输入设备（带唯一 key）。优先 WASAPI 输入设备；无 WASAPI 时返回其它 API。"""
    devs = _sd_audio_devices()
    wasapi = [d for d in devs if d["is_wasapi"]]
    chosen = wasapi or devs
    out: list[dict] = []
    seen: set[str] = set()
    for d in chosen:
        key = mic_device_key(d)
        if key in seen:
            continue
        seen.add(key)
        out.append({
            "key": key,
            "index": d["index"],
            "name": d["name"],
            "hostapi": d["hostapi"],
            "sample_rate": d["sample_rate"],
        })
    return out


def list_microphones() -> list[str]:
    """枚举系统声音输入设备（麦克风）显示名（去重）。"""
    names: list[str] = []
    for d in list_microphone_devices():
        if d["name"] not in names:
            names.append(d["name"])
    return names


def resolve_mic_device(device) -> dict | None:
    """把设置里的设备值解析成 sounddevice 可用的设备信息 + 要传给 sd 的设备参数。

    兼容三种写法：
    - None / ""：系统默认输入（返回 None，由调用方按默认开流）
    - "设备名|WASAPI"（界面下拉的 key）：按名字 + hostapi 精确匹配（不依赖枚举下标，设备增减后仍有效）
    - 纯设备名（旧设置/手填）：优先 WASAPI 同名设备，其次任意同名设备
    - int：旧版索引
    返回 {index, name, hostapi, input_device(用于 sd 的参数)}；找不到返回 None。
    """
    if device is None or device == "":
        return None
    devs = _sd_audio_devices()
    if isinstance(device, int):
        for d in devs:
            if d["index"] == device:
                return {**d, "input_device": d["index"]}
        return None
    raw = str(device)
    name, _, host = raw.partition("|")
    name = name.strip()
    host = host.strip()
    cands = [d for d in devs if d["name"] == name]
    if not cands:
        low = name.lower()
        cands = [d for d in devs if low in d["name"].lower() or d["name"].lower() in low]
    if host:
        cands = [d for d in cands if d["hostapi"].lower() == host.lower()] or cands
    if not cands:
        return None
    pick = next((d for d in cands if d["is_wasapi"]), cands[0])
    # 用「索引」打开（sounddevice 支持 int）；同名多设备也不会选错
    return {**pick, "input_device": pick["index"]}


def mic_db_label(device) -> str:
    """给日志/报错用的可读设备描述（去掉内部 key 的 |host 后缀）。"""
    if not device:
        return "系统默认输入"
    name, _, host = str(device).partition("|")
    return f"{name.strip()}（{host.strip()}）" if host.strip() else name.strip()


def list_output_devices() -> list[str]:
    """枚举系统声音输出设备（用于系统音源 loopback 采集）名称，去重。

    Windows 优先用 PyAudioWPatch 的 WASAPI loopback 设备列表；不可用时退回 soundcard 的扬声器列表。
    """
    names: list[str] = []
    try:
        import pyaudiowpatch as pyaudio

        pa = pyaudio.PyAudio()
        try:
            for d in pa.get_loopback_device_info_generator():
                nm = str(d.get("name", "") or "").strip()
                if nm and nm not in names:
                    names.append(nm)
        finally:
            try:
                pa.terminate()
            except Exception:
                pass
        if names:
            return names
    except Exception:
        pass
    try:
        import soundcard as sc

        for sp in sc.all_speakers():
            nm = str(getattr(sp, "name", "") or "").strip()
            if nm and nm not in names:
                names.append(nm)
    except Exception:
        pass
    return names


class FrameSource:
    """单个音频源的基类：产生 16k 单声道 float32 的 30ms 帧到 frame_q。"""

    kind: str = "base"

    def __init__(self, frame_q: "queue.Queue[tuple[str, np.ndarray]]",
                 recorder=None) -> None:
        self.frame_q = frame_q
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.last_level: float = 0.0
        self.emitted: int = 0       # 已输出帧数（监测“已连接但无声”用）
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
            self.emitted += 1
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
    device: 可选输出设备（loopback 设备名）；None = 跟随系统默认输出设备。
    """

    kind = "system"

    def __init__(self, frame_q: "queue.Queue[tuple[str, np.ndarray]]", device: str | None = None,
                 recorder=None) -> None:
        super().__init__(frame_q, recorder=recorder)
        self.device = device

    def _run(self) -> None:
        try:
            self._run_pyaudiowpatch()
        except ImportError:
            self._run_soundcard()
        except RuntimeError as exc:
            # 默认设备没找到 loopback 时再试 soundcard 兜底；指定设备没找到则直接报错
            if self.device is None and "未找到" in str(exc):
                try:
                    import soundcard  # noqa: F401
                except Exception:
                    raise
                self._run_soundcard()
            else:
                raise

    def _find_loopback(self, pa, pyaudio):
        """按所选设备（或系统默认输出）找对应的 WASAPI loopback 设备信息。"""
        try:
            loopbacks = list(pa.get_loopback_device_info_generator())
        except Exception:
            loopbacks = []
        if self.device:
            wanted = str(self.device)
            for d in loopbacks:
                if str(d.get("name", "")) == wanted:
                    return d
            low = wanted.lower()
            for d in loopbacks:
                nm = str(d.get("name", "")).lower()
                if low in nm or nm in low:
                    return d
            raise RuntimeError(f"找不到系统音源设备：{wanted}（请重新选择输出设备）")
        # 未指定：跟随系统默认输出设备
        try:
            wasapi = pa.get_host_api_info_by_type(pyaudio.paWASAPI)
            default_idx = int(wasapi.get("defaultOutputDevice", -1))
            if default_idx >= 0:
                default_out = pa.get_device_info_by_index(default_idx)
                if default_out.get("isLoopbackDevice"):
                    return default_out
                default_name = str(default_out.get("name", ""))
                if default_name:
                    for dev in loopbacks:
                        if default_name in str(dev.get("name", "")):
                            return dev
        except Exception:
            pass
        if loopbacks:
            return loopbacks[0]   # 兜底：取第一个可用的 loopback 输出
        raise RuntimeError("未找到可用的系统声音输出设备（WASAPI loopback）")

    # -- PyAudioWPatch ------------------------------------------------------
    def _run_pyaudiowpatch(self) -> None:
        import pyaudiowpatch as pyaudio

        pa = pyaudio.PyAudio()
        stream = None
        try:
            loop = self._find_loopback(pa, pyaudio)
            in_rate = int(loop["defaultSampleRate"])
            in_ch_max = max(1, int(loop["maxInputChannels"]))
            frame_in = int(in_rate * FRAME_MS / 1000)

            # 打开流：个别设备不支持 maxInputChannels 声道数，依次尝试 2/1 声道
            stream = None
            last_exc: Exception | None = None
            tried: list[int] = []
            for ch in (in_ch_max, 2, 1):
                if ch in tried or ch > in_ch_max:
                    continue
                tried.append(ch)
                try:
                    stream = pa.open(
                        format=pyaudio.paFloat32,
                        channels=ch,
                        rate=in_rate,
                        frames_per_buffer=frame_in,
                        input=True,
                        input_device_index=int(loop["index"]),
                    )
                    in_ch = ch
                    break
                except Exception as exc:
                    last_exc = exc
                    stream = None
            if stream is None:
                raise RuntimeError(
                    f"无法打开系统音源（{loop.get('name', '')}）：{last_exc}"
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

        if self.device:
            speaker = None
            try:
                speaker = sc.get_speaker(self.device)
            except Exception:
                speaker = None
            if speaker is None:
                low = str(self.device).lower()
                for sp in sc.all_speakers():
                    nm = str(getattr(sp, "name", "")).lower()
                    if low in nm or nm in low:
                        speaker = sp
                        break
            if speaker is None:
                raise RuntimeError(f"找不到系统音源设备：{self.device}（请重新选择输出设备）")
        else:
            speaker = sc.default_speaker()
        mic = sc.get_microphone(id=str(speaker.name), include_loopback=True)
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

        resolved = None
        if self.device:
            resolved = resolve_mic_device(self.device)
            if resolved is None:
                raise RuntimeError(
                    f"找不到麦克风设备：{mic_db_label(self.device)}（请重新选择输入设备）"
                )
        sd_device = resolved["index"] if resolved is not None else None
        try:
            info = sd.query_devices(sd_device, kind="input") if sd_device is not None else sd.query_devices(None, kind="input")
        except Exception as exc:
            if self.device:
                raise RuntimeError(
                    f"找不到麦克风设备：{mic_db_label(self.device)}（请重新选择输入设备）"
                ) from exc
            raise RuntimeError(f"没有可用的麦克风输入设备：{exc}") from exc
        in_rate = int((resolved or info).get("sample_rate") or info.get("default_samplerate") or SAMPLE_RATE)
        channels = min(1, int((resolved or info).get("max_input_channels") or info.get("max_input_channels") or 1)) or 1
        block = int(in_rate * FRAME_MS / 1000)
        # 该设备的默认采样率/声道数不支持时依次回退（很多 USB 麦/WASAPI 设备不接受任意组合）
        opened = False
        last_exc: Exception | None = None
        for rate, ch in ((in_rate, channels), (in_rate, 1), (48000, 1), (44100, 1), (16000, 1)):
            try:
                sd.check_input_settings(device=sd_device, samplerate=rate, channels=ch)
                in_rate, channels, block = rate, ch, int(rate * FRAME_MS / 1000)
                opened = True
                break
            except Exception as exc:
                last_exc = exc
        if not opened:
            raise RuntimeError(
                f"麦克风设备不支持可用录音格式：{mic_db_label(self.device)}（{last_exc}）"
            )
        self._sd_device = sd_device
        self._in_rate = in_rate

        q: "queue.Queue[np.ndarray]" = queue.Queue(maxsize=200)

        def callback(indata, frames, time_info, status):  # noqa: ARG001
            try:
                q.put_nowait(indata.copy())
            except queue.Full:
                pass

        with sd.InputStream(
            device=sd_device,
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

    _KIND_SOURCES = {"system": ("system",), "mic": ("mic",), "both": ("system", "mic"), "none": ()}

    def _wanted(self, kind: str) -> tuple[str, ...]:
        return self._KIND_SOURCES.get(kind, ("system",))

    def _make_source(self, k: str, mic_device: str | int | None,
                     system_device: str | None = None) -> FrameSource:
        if k == "system":
            return SystemAudioSource(self.frame_q, device=system_device, recorder=self._recorder)
        return MicrophoneSource(self.frame_q, device=mic_device, recorder=self._recorder)

    def start(self, kind: str = "system", mic_device: str | int | None = None,
              system_device: str | None = None) -> None:
        self.stop()
        # 清空残留
        while not self.frame_q.empty():
            try:
                self.frame_q.get_nowait()
            except queue.Empty:
                break
        wanted = self._wanted(kind)
        for k in wanted:
            src = self._make_source(k, mic_device, system_device)
            self.sources[k] = src
            src.start()

    def reconfigure(self, kind: str, mic_device: str | int | None = None,
                    system_device: str | None = None) -> list[str]:
        """运行中热切换采集源（不重建帧队列，VAD/识别线程不受影响）。

        只增删/替换发生变化的来源：例如 system→both 只新增 mic；mic→system 只停 mic；
        更换设备（麦克风或系统输出）只替换对应来源；已出错/线程退出（设备拔出）的来源也会被重建。
        返回新启动来源的报错列表（空=正常）。
        """
        wanted = self._wanted(kind)
        # 先停掉不再需要、设备已变或已出错的来源
        for k in list(self.sources.keys()):
            src = self.sources[k]
            dev = system_device if k == "system" else mic_device
            dead = bool(src.error) or (src._thread is not None and not src._thread.is_alive())
            if k not in wanted or dead or getattr(src, "device", None) != dev:
                try:
                    src.stop()
                except Exception:
                    pass
                self.sources.pop(k, None)
        for k in wanted:
            if k in self.sources:
                continue
            src = self._make_source(k, mic_device, system_device)
            self.sources[k] = src
            src.start()
        if self.sources:
            time.sleep(0.3)
        return self.errors()

    def live_sources(self) -> list[str]:
        """当前仍在运行且未报错的来源。"""
        out: list[str] = []
        for k, s in self.sources.items():
            if s.error:
                continue
            t = s._thread
            if t is not None and not t.is_alive():
                continue
            out.append(k)
        return out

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
