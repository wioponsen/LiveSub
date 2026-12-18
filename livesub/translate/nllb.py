"""NLLB-200（CTranslate2 int8）翻译引擎封装。"""
from __future__ import annotations

import logging
import os
import re
import threading
from collections import OrderedDict

import numpy as np

from .. import config

log = logging.getLogger(__name__)

_NLLB_FILES = (
    "model.bin",
    "config.json",
    "shared_vocabulary.txt",
    "sentencepiece.bpe.model",
    "tokenizer.json",
    "special_tokens_map.json",
    "tokenizer_config.json",
)


def ensure_nllb_model(progress_cb=None, download_cb=None, tracker=None) -> str:
    """确保 NLLB 模型文件存在（首次从 HuggingFace 下载），返回模型目录。

    - download_cb: 可选下载进度回调 fn(info: dict)，见 DownloadProgressTracker。
    - 站点回退：先试官方站 https://huggingface.co，失败再依次试
      config.mirror_endpoints()（huggingface_mirrors.txt 里的镜像，内置 hf-mirror.com）。
    - 取消：tracker.cancel() 后，tqdm 进度回调抛 DownloadCancelled 打断下载并向上传播。
    """
    model_dir = config.MODELS_DIR / "nllb-200-distilled-600M-ct2-int8"
    model_bin = model_dir / "model.bin"
    complete = (
        model_bin.exists()
        and model_bin.stat().st_size > 100 * 1024 * 1024   # 模型约 600MB，防残留占位文件
        and all((model_dir / f).exists() for f in ("sentencepiece.bpe.model", "shared_vocabulary.txt"))
    )
    if complete:
        return str(model_dir)
    model_dir.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
    from huggingface_hub import hf_hub_download

    from ..core.download import DownloadCancelled, DownloadProgressTracker

    model_name = "nllb-200-distilled-600M-ct2-int8"
    if tracker is None and download_cb is not None:
        tracker = DownloadProgressTracker(model_name, config.NLLB_REPO, download_cb,
                                          endpoint=config.download_endpoints()[0])
    if tracker is None:
        try:
            from huggingface_hub.utils import disable_progress_bars

            disable_progress_bars()
        except Exception:
            pass

    if progress_cb:
        progress_cb("首次使用需下载翻译模型（约 650MB）…")

    def _pending_files() -> list[str]:
        return [
            f for f in _NLLB_FILES
            if not ((model_dir / f).exists()
                    and (f != "model.bin" or model_bin.stat().st_size > 100 * 1024 * 1024))
        ]

    pending = _pending_files()
    if tracker is not None:
        tracker.set_file_total(len(pending))
        tracker._emit(force=True)  # 立即上报一次（带模型名/网址）

    endpoints = config.download_endpoints()
    last_err: Exception | None = None
    done = False
    try:
        for idx, endpoint in enumerate(endpoints):
            if tracker is not None and tracker.is_cancelled:
                raise DownloadCancelled("下载已中断")
            if idx > 0:
                pending = _pending_files()
                if not pending:
                    done = True
                    break
            if tracker is not None and (idx > 0 or tracker.endpoint != endpoint.rstrip("/")):
                tracker.reset_for_endpoint(endpoint)  # 切换站点：进度归零，UI 显示镜像地址
                if idx > 0:
                    tracker.set_file_total(len(pending))
            ok = True
            for fname in pending:
                if tracker is not None and tracker.is_cancelled:
                    raise DownloadCancelled("下载已中断")
                try:
                    kwargs = {"local_dir": str(model_dir)}
                    if endpoint != config.HF_DEFAULT_ENDPOINT:
                        kwargs["endpoint"] = endpoint
                    if tracker is not None:
                        kwargs["tqdm_class"] = tracker.make_tqdm_class()

                    def _call(fn=fname, kw=kwargs):
                        return hf_hub_download(
                            repo_id=config.NLLB_REPO,
                            filename=fn,
                            **kw,
                        )

                    # 放到后台线程执行并轮询取消：点 ✕ 后即使底层卡在网络调用里也能立即返回
                    from ..core.download import run_abortable

                    run_abortable(_call, tracker)
                except DownloadCancelled:
                    raise
                except Exception as exc:
                    if tracker is not None and tracker.is_cancelled:
                        raise DownloadCancelled("下载已中断") from exc
                    # 部分仓里没有 special_tokens_map.json 等可选文件，忽略；
                    # 必需文件失败 → 当前站点不可用，换下一个站点
                    if fname in ("model.bin", "sentencepiece.bpe.model", "shared_vocabulary.txt", "config.json"):
                        last_err = RuntimeError(f"翻译模型下载失败（{fname}）：{exc}")
                        log.warning("从 %s 下载翻译模型失败：%s", endpoint, exc)
                        ok = False
                        break
                    log.debug("跳过可选文件 %s: %s", fname, exc)
                if tracker is not None:
                    tracker.note_file_done()
            if ok and not _pending_files():
                done = True
                config.remember_working_endpoint(endpoint)   # 后续下载优先用这个可用站点
                break
            if not ok and idx + 1 < len(endpoints):
                continue
    except DownloadCancelled:
        if tracker is not None:
            tracker.mark_cancelled()
        raise
    if tracker is not None:
        tracker.finish()
    if not done and last_err is not None:
        raise last_err
    if not done:
        raise RuntimeError("翻译模型下载未完成")
    return str(model_dir)


def source_code_for(whisper_lang: str, source_override: str | None = None) -> str:
    """Whisper 语言码 -> NLLB 源语言码；未知语言回退英文。"""
    if source_override:
        return source_override
    return config.WHISPER_TO_NLLB.get(whisper_lang or "en", "eng_Latn")


# ---------------------------------------------------------------------------
# 长句切分（解决 NLLB 长句提前 EOS 截断）
# ---------------------------------------------------------------------------
# 实测 NLLB-200-distilled-600M 英→中在约 >=80 字符（两个分句）时经常只翻前半句；
# 其它目标语言（日/法/德/西）同样输入可完整翻译。做法：长句按【分句】切开，
# 每段单独翻译后再拼接——保留分句完整性比按字数硬切自然得多。
_LONG_TEXT_CHARS = 60      # 超过此长度才启动分句翻译
_MAX_CLAUSE_CHARS = 100    # 单个分句超过此长度时再按词切
# 分句标点：英文标点后跟空白处切开；中文标点后没有空白，直接在标点后切
_CLAUSE_SPLIT = re.compile(r"(?<=[.,;:!?])\s+|(?<=[，；：、。！？])")
# 目标语言为 CJK 时，拼接译文不加空格
_CJK_TARGET = {"zho_Hans", "zho_Hant", "jpn_Jpan", "kor_Hang"}


def _split_by_words(text: str, target_chars: int) -> list[str]:
    """对没有标点可切的长文本，按词边界贪心切分。"""
    words = text.split()
    if len(words) <= 1:
        # 无空格的 CJK 文本按字符切
        return [text[i : i + target_chars] for i in range(0, len(text), target_chars)]
    chunks: list[str] = []
    cur: list[str] = []
    cur_len = 0
    for w in words:
        add = len(w) + (1 if cur else 0)
        if cur and cur_len + add > target_chars:
            chunks.append(" ".join(cur))
            cur, cur_len = [w], len(w)
        else:
            cur.append(w)
            cur_len += add
    if cur:
        chunks.append(" ".join(cur))
    return chunks


def split_long_text(text: str, sp=None) -> list[str]:
    """把长文本切成适合 NLLB 的分句段（短句原样返回）。"""
    text = (text or "").strip()
    if not text:
        return []
    if len(text) <= _LONG_TEXT_CHARS:
        return [text]
    # 按分句标点切（保留标点本身）
    clauses = [c.strip() for c in _CLAUSE_SPLIT.split(text) if c and c.strip()]
    pieces: list[str] = []
    for c in clauses:
        if len(c) <= _MAX_CLAUSE_CHARS:
            pieces.append(c)
        else:
            pieces.extend(_split_by_words(c, _MAX_CLAUSE_CHARS))
    return pieces or [text]


def join_translations(parts: list[str], tgt_lang: str) -> str:
    """合并分段译文：CJK 直接拼接，拉丁语系加空格。"""
    parts = [p.strip() for p in parts if p and p.strip()]
    if not parts:
        return ""
    if tgt_lang in _CJK_TARGET:
        return "".join(parts)
    return " ".join(parts)


class NllbTranslator:
    """CTranslate2 NLLB 翻译器。线程安全（内部加锁串行）。"""

    def __init__(self) -> None:
        self._translator = None
        self._sp = None
        self._lock = threading.Lock()
        self._cache: "OrderedDict[tuple[str, str, str], str]" = OrderedDict()
        self._cache_max = 512
        self._device = "cpu"
        self.load_error: str | None = None

    @property
    def loaded(self) -> bool:
        return self._translator is not None

    @property
    def device(self) -> str:
        return self._device

    def load(self, preferred_device: str = "auto", progress_cb=None, download_cb=None, tracker=None) -> None:
        with self._lock:
            if self._translator is not None:
                return
            model_dir = ensure_nllb_model(progress_cb, download_cb, tracker=tracker)
            import ctranslate2
            import sentencepiece as spm

            try:
                from ..asr.whisper_engine import detect_device

                device, _ = detect_device(preferred_device)
            except Exception:
                device = "cpu"
            if device == "cuda":
                try:
                    self._translator = ctranslate2.Translator(
                        model_dir, device="cuda", compute_type="int8_float16"
                    )
                    self._device = "cuda"
                except Exception as exc:
                    log.warning("NLLB GPU 加载失败，回退 CPU: %s", exc)
                    self._translator = ctranslate2.Translator(model_dir, device="cpu", compute_type="int8")
                    self._device = "cpu"
            else:
                self._translator = ctranslate2.Translator(model_dir, device="cpu", compute_type="int8")
                self._device = "cpu"
            self._sp = spm.SentencePieceProcessor()
            self._sp.Load(os.path.join(model_dir, "sentencepiece.bpe.model"))
            self.load_error = None

    def release(self) -> None:
        self._translator = None
        self._sp = None
        self._cache.clear()

    def translate(self, text: str, src_lang: str = "eng_Latn", tgt_lang: str = "zho_Hans") -> str:
        """翻译一条文本；失败返回空串（调用方自行回退原文）。"""
        text = (text or "").strip()
        if not text:
            return ""
        if src_lang == tgt_lang:
            return text
        key = (text, src_lang, tgt_lang)
        with self._lock:
            if key in self._cache:
                self._cache.move_to_end(key)
                return self._cache[key]
        try:
            out = self._translate_uncached(text, src_lang, tgt_lang)
        except Exception as exc:
            log.warning("翻译失败：%s", exc)
            return ""
        with self._lock:
            self._cache[key] = out
            while len(self._cache) > self._cache_max:
                self._cache.popitem(last=False)
        return out

    def _translate_uncached(self, text: str, src_lang: str, tgt_lang: str) -> str:
        if self._translator is None or self._sp is None:
            raise RuntimeError("翻译模型尚未加载")
        # NLLB-600M 对较长句子（实测 >~60 字符 / 25+ 词，尤其英→中）会提前输出
        # EOS，只翻出前半句。长句先按标点/词边界切段，逐段翻译后合并。
        segments = split_long_text(text, self._sp)
        outputs = [self._translate_one(seg, src_lang, tgt_lang) for seg in segments]
        outputs = [o for o in outputs if o]
        if not outputs:
            return ""
        if len(outputs) == 1:
            return outputs[0]
        return join_translations(outputs, tgt_lang)

    def _translate_one(self, text: str, src_lang: str, tgt_lang: str) -> str:
        pieces = self._sp.encode(text, out_type=str)
        tokens = [src_lang] + pieces + ["</s>"]
        with self._lock:
            results = self._translator.translate_batch(
                [tokens],
                target_prefix=[[tgt_lang]],
                beam_size=2,
                max_decoding_length=int(min(512, max(32, len(pieces) * 2.5 + 16))),
                no_repeat_ngram_size=3,
                repetition_penalty=1.05,
            )
        hyp = results[0].hypotheses[0]
        if hyp and hyp[0] == tgt_lang:
            hyp = hyp[1:]
        return self._sp.decode(hyp).strip()

    def translate_batch(
        self,
        texts: list[str],
        src_langs: list[str],
        tgt_lang: str = "zho_Hans",
    ) -> list[str]:
        return [self.translate(t, s, tgt_lang) for t, s in zip(texts, src_langs)]
