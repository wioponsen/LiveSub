<p align="center">
  <img src="docs/images/icon_256.png" width="112" alt="LocalLiveSub icon">
</p>

<h1 align="center">LocalLiveSub</h1>

<p align="center">
  <b>本地 AI 实时字幕 / 实时翻译</b><br>
  系统声音或麦克风 → 本地语音识别 → 本地翻译 → 桌面悬浮字幕条
</p>

<p align="center">
  <a href="https://github.com/wioponsen/LocalLiveSub"><img src="https://img.shields.io/badge/GitHub-wioponsen%2FLocalLiveSub-181717.svg" alt="GitHub"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-3FB6A8.svg" alt="License: MIT"></a>
  <img src="https://img.shields.io/badge/platform-Windows%2010%2F11-1B2E3B.svg" alt="Platform">
  <img src="https://img.shields.io/badge/python-3.10%2B-3776AB.svg" alt="Python">
  <img src="https://img.shields.io/badge/offline-100%25-2E8F84.svg" alt="Offline">
</p>

---

LocalLiveSub 是一款 Windows 桌面工具：实时采集**系统声音**（WASAPI loopback）或**麦克风**，用本地模型完成语音识别（faster-whisper）与翻译（NLLB-200），在桌面顶部以歌词式悬浮字幕条显示原文与译文；同时支持字幕记录、SRT/TXT/Markdown/JSON 导出、分段录音与全局快捷键。除首次下载模型外，全程离线运行，不上传任何音频或文本。

## 功能特性

- **实时字幕**：说话时原文即时刷新；句末先显示原文，译文完成后自动补上
- **本地识别与翻译**：faster-whisper（`small` / `medium` / `large-v3-turbo`）+ NLLB-200 600M；NVIDIA 显卡自动加速，失败自动回退 CPU
- **悬浮字幕条**：无边框、置顶、半透明；默认点击穿透（锁定）；解锁后可拖动并调整字号、原文颜色、译文颜色（各 8 种预设）；位置自动记忆
- **实时翻译开关**：关闭后仅显示识别原文（不加载翻译模型）；运行中切换立即生效
- **音源开关与设备**：「系统音源」「麦克风音源」各带独立开关（默认开系统音源、关麦克风音源），下拉框实时枚举系统的输出/输入设备；运行中可随时切换
- **字幕记录与导出**：SQLite 落库；导出 SRT / TXT / Markdown / JSON；双时间戳（系统时间 | 相对开始时间）
- **分段录音**：手动「开始录音 / 结束录音」，按来源保存 16k WAV 与对应字幕；支持多来源混音
- **全局快捷键**：开始/停止、开始录音/结束录音、显示字幕条、实时翻译，默认不绑定，可一键填充推荐组合
- **系统托盘**：点击最小化按钮缩到托盘继续后台运行；点击窗口关闭按钮（✕）停止引擎并正常退出；右键菜单含全部常用操作，并显示已设置的快捷键
- **模型下载进度与镜像回退**：日志区显示下载进度条（模型名、网址、大小、百分比），可随时 ✕ 中断；官方站不可达时自动回退 HuggingFace 镜像

## 界面预览

### 主界面（运行中）

实时字幕预览、字幕记录（双语 + 双时间戳）、左侧全部设置与运行日志，顶部一行可切换「实时翻译」与开始/停止。

![主界面运行中](docs/images/main_running.png)

### 桌面悬浮字幕条

无边框置顶的半透明字幕条：原文（暖黄）与译文（白色）分行显示，像歌词一样底边固定；锁定后点击穿透，解锁后顶部出现字号/颜色/锁定/关闭操作栏（下图）。

| 锁定状态（点击穿透） | 解锁状态（可拖动 + 操作栏） |
|---|---|
| ![悬浮字幕条锁定](docs/images/ov_locked.png) | ![悬浮字幕条解锁](docs/images/ov_unlocked.png) |

### 首次使用：模型下载进度与镜像回退

下载模型时在左下角日志区显示模型名、网址、大小与进度条；无法访问官方站时自动改用镜像；点 ✕ 立即中断并停止本次开始流程。

![模型下载进度](docs/images/download_progress.png)

### 其他窗口

| 快捷键设置（可一键填充推荐快捷键） | 托盘右键菜单（显示已设快捷键） |
|---|---|
| ![快捷键设置](docs/images/hotkey_dialog_recommended.png) | ![托盘菜单](docs/images/tray_menu.png) |

![关于](docs/images/about.png)

<details>
<summary>启动初始界面</summary>

![初始界面](docs/images/main_log.png)

</details>

## 快速开始

### 方式一：下载 Release（推荐）

1. 前往 Releases 页面下载最新的 `LocalLiveSub.zip`，解压到任意目录（例如 `D:\LocalLiveSub\`）。
2. 双击 `LocalLiveSub.exe` 启动。
3. 首次点击「开始」时会自动下载模型（约 2.2 GB，存放于 exe 同级的 `models\` 目录）。也可以把已下载好的 `models\` 文件夹直接拷到 exe 同级目录离线使用。
4. 如果官方 HuggingFace 站点无法访问，程序会自动改用镜像 `https://hf-mirror.com`；也可在 `huggingface_mirrors.txt` 中追加镜像地址。

### 方式二：从源码运行

环境要求：Windows 10/11、Python 3.10+（推荐 3.11）。GPU 可选：NVIDIA 显卡（≥ 8GB 显存）可启用 CUDA 加速；没有 GPU 时使用 `small` 模型也能用 CPU 实时运行。

```powershell
git clone https://github.com/wioponsen/LocalLiveSub.git
cd APP
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python run.py
```

> GPU 加速需要额外安装 CUDA 运行时：`pip install nvidia-cublas-cu12 nvidia-cudnn-cu12`（已安装 NVIDIA 驱动即可）。
> 若 `pip install PyAudioWPatch` 失败，可先安装其 [wheel](https://github.com/s0d3s/PyAudioWPatch/releases)。

## 使用方法

1. **打开音源**：看视频/网课打开「系统音源」；面对面/自己说话打开「麦克风音源」；会议双方都说话则两个都打开。下拉框可选具体设备（「↻」重新枚举设备），默认跟随系统当前输出/输入。
2. **选择语言**：源语言（默认自动检测）与「翻译为」。
3. **点击「开始」**：状态变为「正在运行」后开始识别；顶部「实时翻译」可随时开关。
4. **显示字幕条**：打开「悬浮字幕条」卡片标题右侧的「显示字幕条」开关。
   - 默认**锁定**：点击穿透、不挡鼠标，不显示操作栏。
   - 在面板取消勾选「锁定字幕条」后可拖动字幕条（位置会记住），顶部出现操作栏：字号 A− / A+、原文/译文颜色、锁定、关闭；滚轮也可调字号，Esc 隐藏。
5. **导出字幕**：点击「字幕记录」卡片右下角的「导出字幕」保存为 SRT / TXT / Markdown / JSON。
6. **录音**：点击「开始录音」/「结束录音」，每段录音保存在 `record/<时间戳>/`（WAV + 字幕副本）；「混音…」可把多来源 WAV 合成一个文件。
7. **全局快捷键**：点顶部「快捷键设置」，为 4 个功能录入组合键（默认全部未设置）；点「推荐快捷键」可一键填入推荐组合：

   | 功能 | 推荐快捷键 |
   |---|---|
   | 开始 / 停止 | `Ctrl+Alt+S` |
   | 开始录音 / 结束录音 | `Ctrl+Alt+R` |
   | 实时翻译 | `Ctrl+Alt+T` |
   | 显示/隐藏字幕条 | `Ctrl+Alt+O` |

8. **启动等待**：首次使用或模型未下载时，点「开始」后需等待所需模型（语音识别 + 开启翻译时的翻译模型）全部下载并加载完成，状态才会变为「正在运行」；期间可点进度条右侧 ✕ 中断。
9. **托盘与退出**：点窗口最小化（—）会缩到托盘继续运行（点击托盘图标可重新打开）；点窗口关闭（✕）会停止识别/翻译引擎并正常退出程序。

## 模型说明

| 模型 | 大小 | 说明 |
|---|---|---|
| `large-v3-turbo`（默认） | ~1.6 GB | 精度与速度平衡最好 |
| `medium` | ~1.5 GB | 显存更省 |
| `small` | ~0.5 GB | CPU 也能实时 |
| NLLB-200 600M ct2 int8 | ~0.65 GB | 翻译模型，开启翻译时自动下载 |

模型首次使用自动从 HuggingFace 下载到程序目录 `models\`（也可在界面底部用「迁移模型…」迁移到其他磁盘）。可手动下载 `mobiuslabsgmbh/faster-whisper-large-v3-turbo` 与 `JustFrederik/nllb-200-distilled-600M-ct2-int8` 放入对应目录离线使用。

## 常见问题

| 现象 | 处理 |
|---|---|
| 首次下载很慢 / 官网无法访问 | 程序会自动回退镜像 `https://hf-mirror.com`（可在程序目录 `huggingface_mirrors.txt` 追加镜像；一旦某镜像成功，后续模型下载会优先使用该镜像，除非它也失效）；进度条右侧的 ✕ 可立即中断下载并停止本次开始流程 |
| GPU 未启用 / 报 cuDNN 错误 | 安装 `nvidia-cublas-cu12 nvidia-cudnn-cu12`；程序会自动回退 CPU，也可在面板把「运行设备」设为 CPU 并使用 `small` 模型 |
| 提示找不到 WASAPI loopback 设备 | 确认系统有可用的扬声器/耳机，或改用「麦克风」 |
| 字幕有延迟 | 使用 GPU + `large-v3-turbo` 通常 1–2 秒；调小「断句静音」可更快出句 |
| 一句话被切成几段 | 把「句子合并窗口」调到 800–1500 ms，或增大「断句静音」 |
| 外放时麦克风重复识别 | 外放时选「系统声音」；使用麦克风时建议戴耳机 |
| 翻译为空 | 翻译模型可能仍在后台加载，稍等即可；查看左下角运行日志 |

更多问题、打包说明与开发细节见 [docs/开发文档.md](docs/开发文档.md)，架构设计见 [docs/方案设计.md](docs/方案设计.md)。

## 打包（开发者）

```powershell
pip install pyinstaller
pyinstaller LocalLiveSub.spec --noconfirm
```

产物为 `dist\LocalLiveSub\LocalLiveSub.exe`（单目录 onedir），已带应用图标、VAD 模型与镜像配置；`livesub.db`、`settings.json`、`models\`、`record\` 均位于 exe 同级目录。详见 [docs/开发文档.md](docs/开发文档.md)。

## 技术栈

- **界面**：PySide6（Qt 6）
- **语音识别**：faster-whisper / CTranslate2
- **翻译**：NLLB-200 distilled 600M（CTranslate2 int8）+ SentencePiece
- **语音活动检测**：Silero VAD（ONNX Runtime）
- **音频采集**：PyAudioWPatch（WASAPI loopback）+ python-sounddevice
- **模型下载**：Hugging Face Hub
- **存储**：SQLite

## 项目主页

- GitHub：https://github.com/wioponsen/LocalLiveSub

## 作者

- **wioponsen**
- 邮箱：wioponsen@gmail.com
- GitHub：https://github.com/wioponsen/LocalLiveSub

## 致谢

感谢以下开源项目与模型（详见程序内「关于」页面）：

- [faster-whisper](https://github.com/SYSTRAN/faster-whisper) / [CTranslate2](https://github.com/OpenNMT/CTranslate2)（MIT）
- [OpenAI Whisper](https://github.com/openai/whisper) 语音识别模型（MIT）
- [NLLB-200](https://huggingface.co/facebook/nllb-200-distilled-600M)（Meta AI，CC-BY-NC 4.0）
- [Silero VAD](https://github.com/snakers4/silero-vad)（MIT）
- [ONNX Runtime](https://onnxruntime.ai/)（MIT）
- [PySide6 / Qt for Python](https://doc.qt.io/qtforpython-6/)（LGPL-3.0）
- [PyAudioWPatch](https://github.com/s0d3s/PyAudioWPatch)（MIT）、[python-sounddevice](https://github.com/spatialaudio/python-sounddevice)（MIT）
- [SentencePiece](https://github.com/google/sentencepiece)（Apache-2.0）、[Hugging Face Hub](https://github.com/huggingface/huggingface_hub)（Apache-2.0）
- NumPy（BSD-3-Clause）、SQLite（Public Domain）

## 许可证

本项目代码以 [MIT License](LICENSE) 开源。

> 说明：软件会下载并加载第三方模型，模型本身遵循各自许可（例如 NLLB-200 为 CC-BY-NC 4.0，仅限非商业用途；Whisper 为 MIT）。使用时请遵守对应模型许可。程序图标（`livesub/assets/icon.*`）为本项目原创设计，可随项目一并使用。
