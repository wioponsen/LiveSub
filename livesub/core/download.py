"""模型下载进度捕获与取消、HuggingFace 镜像配置。

- huggingface_hub 的 ``snapshot_download`` / ``hf_hub_download`` 支持 ``tqdm_class``；
  这里传入自定义 tqdm 子类，把进度（字节 / 文件数 / 当前文件名）汇总成结构化字典，
  经回调上报给 UI（运行日志 + 进度条）。不依赖控制台，无控制台打包（stdio 为 None）也安全。
- 取消：``DownloadCancelled`` 异常 + ``DownloadProgressTracker.cancel()`` 置事件；
  下载线程的 tqdm 进度回调（以及文件间检查点）发现事件后抛 DownloadCancelled 打断下载。
- 镜像：``config.mirror_endpoints()`` 读取程序目录的 ``huggingface_mirrors.txt``
  （内置 https://hf-mirror.com/，用户可追加）；官方站失败时依次尝试镜像。
"""
from __future__ import annotations

import os
import threading
import time


_DEVNULL = None


def _devnull():
    """所有进度条统一写到 devnull（静默，不影响界面）。"""
    global _DEVNULL
    if _DEVNULL is None:
        try:
            _DEVNULL = open(os.devnull, "w", encoding="utf-8", errors="replace")
        except Exception:
            import io

            _DEVNULL = io.StringIO()
    return _DEVNULL


class DownloadCancelled(Exception):
    """用户中断了模型下载。"""


def _abort_hf_transport() -> None:
    """主动打断 huggingface_hub 的在途下载（让取消立即生效）。

    1) 关闭共享 HTTP 客户端：正在 ``iter_bytes`` 阻塞读的请求立刻抛错返回；
    2) 中止 hf_xet 会话：取消 hf_xet 的进行中 Rust 下载（它只在内部回调时才会回到
       Python 的 tqdm 进度回调，不主动中止的话可能要等很久）。
    任一不可用都静默跳过（例如 hf_xet 未安装）。
    """
    try:
        from huggingface_hub.utils import close_session

        close_session()
    except Exception:
        pass
    try:
        from huggingface_hub.utils._xet import abort_xet_session

        abort_xet_session()
    except Exception:
        pass
    # 兼容旧版 huggingface_hub：模块内私有全局 session 也尝试关闭
    try:
        import sys as _sys

        mod = _sys.modules.get("huggingface_hub.file_download")
        sess = getattr(mod, "_SESSION", None) if mod is not None else None
        if sess is not None and hasattr(sess, "close"):
            sess.close()
    except Exception:
        pass


def run_abortable(fn, tracker=None, poll_interval: float = 0.05):
    """在后台线程中执行阻塞下载调用 ``fn()``，让取消可以「立即」返回。

    背景：huggingface_hub 的下载最终阻塞在 C 层网络调用里（TCP 连接 / TLS 握手 / 读
    10MB chunk / hf_xet 的 Rust 下载），单靠进度回调里检查取消标志可能要等很久才
    生效。这里把下载放到守护线程，调用方每 50ms 轮询一次 ``tracker.is_cancelled``；
    一旦用户点了 ✕，调用方立刻抛 ``DownloadCancelled`` 返回（底层线程被 tracker.cancel()
    触发的 ``_abort_hf_transport`` 打断后自行结束，结果不再使用）。
    """
    if tracker is None:
        return fn()
    box: dict = {}
    done = threading.Event()

    def _target():
        try:
            box["result"] = fn()
        except BaseException as exc:  # 包括 DownloadCancelled / 网络异常
            box["exc"] = exc
        finally:
            done.set()

    t = threading.Thread(target=_target, daemon=True, name="hf-download")
    t.start()
    while not done.wait(poll_interval):
        if tracker.is_cancelled:
            raise DownloadCancelled("下载已中断")
    if tracker.is_cancelled:
        raise DownloadCancelled("下载已中断")
    if "exc" in box:
        raise box["exc"]
    return box.get("result")


class DownloadProgressTracker:
    """汇总一次模型下载的进度并通过 ``callback(info: dict)`` 上报。

    info 字段：
        model, repo, url         模型名 / 仓库 / 网页地址（当前使用的站点）
        mirror                   当前使用的镜像地址（官方站时为 ""）
        file                     当前文件名（聚合进度条时为 ""）
        done, total              当前已下载 / 总字节（total=0 表示未知）
        files_done, files_total  文件数进度（可用时）
        finished                 是否已完成
        cancelled                是否被用户中断
    """

    def __init__(self, model: str, repo: str, callback=None, *, min_interval: float = 0.15,
                 endpoint: str | None = None) -> None:
        self.model = model
        self.repo = repo
        self._base_endpoint = "https://huggingface.co"
        self.endpoint = (endpoint or "").rstrip("/") or self._base_endpoint
        self.url = f"{self.endpoint}/{repo}"
        self.callback = callback
        self._min_interval = max(0.0, float(min_interval))
        self._lock = threading.Lock()
        self._bytes_bars: dict[int, dict] = {}
        self._files_done = 0
        self._files_total = 0
        self._done = 0
        self._total = 0
        self._file = ""
        self._last_emit = 0.0
        self._finished = False
        # 取消：cancel() 置位；下载线程的 tqdm 回调看到后抛 DownloadCancelled
        self._cancel_evt = threading.Event()
        self._cancelled = False

    # ---- 取消 ---------------------------------------------------------------
    def cancel(self) -> None:
        """请求中断下载（线程安全），并主动打断底层网络/xet 传输让取消立即生效。

        huggingface_hub 的下载要么走 HTTP 流（按 10MB chunk 才回调进度，慢网下可能要等
        很久才轮到下一次检查），要么走 hf_xet 的 Rust 下载（只在内部进度回调时才会
        调到 Python）。所以除了置取消标志，还要：
          - 关闭 huggingface_hub 共享 HTTP 客户端（在途请求立即报错返回）；
          - 中止 hf_xet 会话（取消进行中的 Rust 下载操作）。
        在后台线程里执行，避免 UI 点击被阻塞。
        """
        self._cancel_evt.set()
        threading.Thread(target=_abort_hf_transport, daemon=True, name="dl-abort").start()

    @property
    def is_cancelled(self) -> bool:
        return self._cancel_evt.is_set()

    def _check_cancel(self) -> None:
        if self._cancel_evt.is_set():
            raise DownloadCancelled("下载已中断")

    def reset_for_endpoint(self, endpoint: str | None) -> None:
        """切换下载站点（官方站失败回退镜像时调用）：重置已下载统计。"""
        with self._lock:
            self.endpoint = (endpoint or "").rstrip("/") or self._base_endpoint
            self.url = f"{self.endpoint}/{self.repo}"
            self._bytes_bars.clear()
            self._files_done = 0
            self._files_total = 0
            self._done = 0
            self._total = 0
            self._file = ""
            self._finished = False
            self._last_emit = 0.0
        self._emit(force=True)

    # ---- tqdm 工厂 ----------------------------------------------------------
    def make_tqdm_class(self):
        tracker = self
        from tqdm.auto import tqdm as _tqdm_auto

        class _ProgressTqdm(_tqdm_auto):
            def __init__(self, *args, **kwargs):
                kwargs.pop("name", None)
                kwargs["file"] = _devnull()
                if kwargs.get("disable") is None:
                    kwargs["disable"] = False
                if kwargs.get("unit") is None:
                    kwargs["unit"] = "it"
                self._t_id = id(self)
                self._t_desc = str(kwargs.get("desc") or "")
                self._t_closing = False
                tracker._check_cancel()
                super().__init__(*args, **kwargs)
                tracker._on_bar(self._t_id, self._t_desc, self.n, self.total, getattr(self, "unit", ""))

            def display(self, msg=None, pos=None):
                if not getattr(self, "_t_closing", False):
                    tracker._check_cancel()
                try:
                    tracker._on_bar(self._t_id, self._t_desc, self.n, self.total, getattr(self, "unit", ""))
                except DownloadCancelled:
                    raise
                except Exception:
                    pass
                return super().display(msg, pos)

            def update(self, n=1):
                if not getattr(self, "_t_closing", False):
                    tracker._check_cancel()
                return super().update(n)

            def close(self):
                # 关闭时（含被取消后的 __del__/收尾）不再抛取消异常
                self._t_closing = True
                try:
                    tracker._on_bar(self._t_id, self._t_desc, self.n, self.total, getattr(self, "unit", ""))
                except DownloadCancelled:
                    pass
                except Exception:
                    pass
                try:
                    super().close()
                except DownloadCancelled:
                    pass

        return _ProgressTqdm

    # ---- 内部 ---------------------------------------------------------------
    def _on_bar(self, tid: int, desc: str, n, total, unit: str) -> None:
        if self._cancel_evt.is_set():
            raise DownloadCancelled("下载已中断")
        with self._lock:
            desc = str(desc or "")
            n = int(n or 0)
            total = int(total or 0)
            if desc.startswith("Fetching"):
                self._files_done = n
                if total:
                    self._files_total = total
            elif unit == "B" or "bytes" in desc.lower():
                self._bytes_bars[tid] = {
                    "desc": desc,
                    "n": n,
                    "total": total,
                    "ts": time.monotonic(),
                }
                # 取最近更新的字节进度条（并发聚合条 / 单文件条都适用）
                best = max(self._bytes_bars.values(), key=lambda b: (b["ts"], b["total"]))
                self._done = best["n"]
                self._total = best["total"]
                d = best["desc"]
                aggregate = d.startswith(("Downloading", "Reconstructing"))
                self._file = "" if aggregate else d
            elif total > 0:
                # 通用文件数 / 条目进度条（如自定义 tqdm_class 直接用于统计）
                self._done = n
                self._total = total
                self._file = desc
            self._emit(force=False)

    def _emit(self, force: bool) -> None:
        now = time.monotonic()
        if not force and now - self._last_emit < self._min_interval:
            return
        self._last_emit = now
        cb = self.callback
        if cb is None:
            return
        info = {
            "model": self.model,
            "repo": self.repo,
            "url": self.url,
            "mirror": "" if self.endpoint == self._base_endpoint else self.endpoint,
            "file": self._file,
            "done": self._done,
            "total": self._total,
            "files_done": self._files_done,
            "files_total": self._files_total,
            "finished": self._finished,
            "cancelled": self._cancelled,
        }
        try:
            cb(info)
        except Exception:
            pass

    # ---- 外部接口 -----------------------------------------------------------
    def set_file_total(self, total: int) -> None:
        """多文件逐个下载时，告知总文件数（用于显示 文件 i/N）。"""
        with self._lock:
            self._files_total = int(total)

    def note_file_done(self) -> None:
        """多文件逐个下载时，一个文件下完调用一次。"""
        with self._lock:
            self._files_done += 1
            self._emit(force=True)

    def finish(self) -> None:
        """下载结束：上报 finished=True（进度归 100%）。"""
        with self._lock:
            self._finished = True
            if self._total > 0:
                self._done = self._total
            self._emit(force=True)

    def mark_cancelled(self) -> None:
        """已被用户中断：上报 cancelled=True（UI 复位进度区）。"""
        with self._lock:
            self._cancelled = True
            self._finished = False
        self._emit(force=True)
