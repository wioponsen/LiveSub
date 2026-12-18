"""Silero VAD 封装：30ms 帧级别的语音/非语音判定。

直接用 onnxruntime 运行随 silero-vad 包自带的 silero_vad.onnx（2.2MB，CPU，~0.2ms/帧），
不依赖 torch。注意 Silero v5 的 ONNX 模型每步需要喂 512 采样：
输入 = 上一块的最后 64 采样（context） + 当前 512 采样（共 576）。
"""
from __future__ import annotations

import importlib.util
import pathlib
import sys

import numpy as np

from .capture import SAMPLE_RATE

ONNX_STEP = 512
ONNX_CONTEXT = 64
_ONNX_NAMES = ("silero_vad.onnx", "silero_vad_16k_op15.onnx")


def _candidate_dirs() -> list[pathlib.Path]:
    """VAD ONNX 数据文件可能所在目录（源码安装 / PyInstaller onedir/onefile）。"""
    dirs: list[pathlib.Path] = []
    try:
        spec = importlib.util.find_spec("silero_vad")
        if spec is not None and spec.submodule_search_locations:
            dirs.append(pathlib.Path(list(spec.submodule_search_locations)[0]) / "data")
    except Exception:
        pass
    # PyInstaller 打包：--collect-data silero_vad 会把 data/ 放到资源目录
    meipass = getattr(sys, "_MEIPASS", None)
    if meipass:
        base = pathlib.Path(meipass)
        dirs += [base / "silero_vad" / "data", base / "data", base]
    # 打包版兜底：exe 同级（程序目录）与 _internal 下的 silero_vad/data
    try:
        if getattr(sys, "frozen", False):
            exe_dir = pathlib.Path(sys.executable).resolve().parent
            for base in (exe_dir, exe_dir / "_internal"):
                dirs += [base / "silero_vad" / "data", base / "data"]
    except Exception:
        pass
    # 兜底：faster-whisper 自带的 VAD 模型（形状不同，仅作最后手段）不在此处
    try:
        import site

        for sp in site.getsitepackages():
            dirs.append(pathlib.Path(sp) / "silero_vad" / "data")
    except Exception:
        pass
    return dirs


def _find_onnx() -> pathlib.Path | None:
    for data in _candidate_dirs():
        for name in _ONNX_NAMES:
            p = data / name
            try:
                if p.exists():
                    return p
            except OSError:
                continue
    return None


class SileroVad:
    """逐帧给出语音概率。

    - 优先使用 onnxruntime + silero_vad.onnx（内部维护 context 与 state）
    - 没有 onnxruntime/silero-vad 时降级为能量阈值（保证程序可运行）
    """

    def __init__(self, threshold: float = 0.5) -> None:
        self.threshold = threshold
        self._session = None
        self._mode = "energy"
        self.init_error: str | None = None      # 降级原因（None=正常/尚未尝试）
        self._state = np.zeros((2, 1, 128), dtype=np.float32)
        self._context = np.zeros((1, ONNX_CONTEXT), dtype=np.float32)
        self._sr = np.array(SAMPLE_RATE, dtype=np.int64)
        self._energy_threshold = 0.012
        self._buf = np.zeros(0, dtype=np.float32)
        self._last_out = 0.0
        self._init_onnx()

    def _init_onnx(self) -> None:
        path = _find_onnx()
        if path is None:
            self.init_error = "找不到 silero_vad.onnx（silero-vad 包未正确安装/打包）"
            return
        try:
            import onnxruntime as ort

            opts = ort.SessionOptions()
            opts.inter_op_num_threads = 1
            opts.intra_op_num_threads = 1
            self._session = ort.InferenceSession(str(path), sess_options=opts, providers=["CPUExecutionProvider"])
            self._mode = "onnx"
            self.reset()
            self.init_error = None
        except Exception as exc:
            self._session = None
            self._mode = "energy"
            self.init_error = f"onnxruntime 无法加载 {path.name}：{exc}"

    @property
    def mode(self) -> str:
        return self._mode

    def reset(self) -> None:
        """新的一段音频开始前重置内部循环状态。"""
        self._state = np.zeros((2, 1, 128), dtype=np.float32)
        self._context = np.zeros((1, ONNX_CONTEXT), dtype=np.float32)
        self._buf = np.zeros(0, dtype=np.float32)
        self._last_out = 0.0

    def probability(self, frame: np.ndarray) -> float:
        """对当前帧返回语音概率（帧长度任意；onnx 模式下内部按 512 采样步进）。"""
        if frame.size == 0:
            return 0.0
        if self._mode == "onnx" and self._session is not None:
            try:
                buf = np.concatenate([self._buf, frame.astype(np.float32, copy=False)])
                while buf.size >= ONNX_STEP:
                    chunk = buf[:ONNX_STEP].reshape(1, ONNX_STEP)
                    inp = np.concatenate([self._context, chunk], axis=1)
                    out, self._state = self._session.run(
                        ["output", "stateN"],
                        {"input": inp, "state": self._state, "sr": self._sr},
                    )
                    self._last_out = float(out[0][0])
                    self._context = chunk[:, -ONNX_CONTEXT:]
                    buf = buf[ONNX_STEP:]
                self._buf = buf
                return self._last_out
            except Exception:
                self._mode = "energy"
        return 0.0

    def is_speech(self, frame: np.ndarray) -> bool:
        if frame.size == 0:
            return False
        if self._mode == "onnx":
            return self.probability(frame) >= self.threshold
        rms = float(np.sqrt(np.mean(np.square(frame))))
        return rms >= self._energy_threshold
