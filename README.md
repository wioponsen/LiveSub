# LiveSub · 本地 AI 实时翻译 / 实时字幕

Windows 桌面应用：实时采集 **系统声音** 和/或 **麦克风**，用本地模型做语音识别（faster-whisper）与翻译（NLLB-200 + CTranslate2），以 **控制面板 + 桌面悬浮字幕条** 呈现，支持字幕记录与导出（SRT/TXT/Markdown/JSON）。运行时全程离线。

> 设计文档见 [docs/方案设计.md](docs/方案设计.md)

## 功能

- 音频来源：系统声音（WASAPI loopback）/ 麦克风 / 两者同时
- 语音识别：faster-whisper，GPU 自动启用（CUDA int8_float16），失败回退 CPU
- 断句：Silero VAD（ONNX，不依赖 torch），静音阈值可调
- 实时两段式字幕：说话过程中 **原文实时刷新**；翻译候选另起一行（与原文分行、不阻塞原文）；句末 **先出原文字幕**，翻译完成后补上译文（不用等翻译）
- 语音转文字始终开启（ASR 不可关闭）；`实时翻译` 可开关（位于顶部「开始」按钮同一行）——关闭即「仅 ASR」模式（不加载翻译模型、只显示原文）；运行中切换实时翻译**立即生效**（打开时自动加载翻译模型，后续句子开始翻译）
- 设置生效时机：**运行中可即时生效**——音频来源、麦克风设备（热切换采集源，不重启识别）、源语言/翻译为、断句静音、句子合并窗口、实时翻译开关、悬浮字幕条全部外观/位置/锁定/显示原文；**仅启动时生效**——语音识别模型、运行设备（运行中这两个下拉框会锁定为不可修改，停止后可调整）
- 翻译：NLLB-200-distilled-600M（CTranslate2 int8），源语言自动检测，目标语言可选
- 悬浮字幕条：无边框置顶、半透明；宽度默认占屏幕可用宽度的 86%（宽屏上长句尽量不换行、左对齐，像歌词一样底边固定向上生长）；原文颜色与译文颜色**分开设置**，各提供 8 种常用预设（白/暖黄/琥珀橙/天蓝/草绿/浅紫/薄荷/柔粉）；默认**锁定**（点击穿透、不可拖动），解锁后可拖动位置（位置自动记住）并在字幕条顶部显示操作栏：字号 A−/A+、原文/译文颜色圆点、锁定、关闭（滚轮也可调字号）；不透明度等设置变更只改样式、不会移动字幕位置
- 录音记录：「字幕记录」卡片底部按钮行里的「开始录音」/「结束录音」按钮（需先点「开始」启动识别）。每段录音保存到 `record/<开始时间戳>/`：`audio_system.wav` / `audio_mic.wav`（16k 单声道 WAV，时间轴 t=0 = 点击「开始录音」的时刻）+ `subtitles.srt/txt/md/json`（只含落在本段录音时间窗内的字幕，且时间偏移已对齐到开始录音）+ `session.json`；`livesub.db` 里的字幕记录保持不变（系统时间 ts + 相对「开始」的偏移）；迟到完成的字幕/译文会补写进最近一段录音目录。运行中可多次开始/结束录音，每次生成一个目录；「混音…」把一段录音的多来源 WAV 合成 audio_mix.wav，「录音目录」打开 record/
- 记录与导出：SQLite 落库，导出 SRT / TXT / Markdown / JSON；每条字幕保留**双时间戳**——系统时间（HH:MM:SS，存 segments.ts）和相对开始时间（mm:ss，t_start），字幕记录列表与 TXT/Markdown 导出显示为 `HH:MM:SS | mm:ss`（SRT 仍用标准时间码）
- 运行日志：窗口左下角「运行日志」面板；顶部状态栏只显示开始/停止（就绪/正在启动…/正在运行/已停止），模型加载进度、导出、迁移、错误等其它消息都写入运行日志
- 系统托盘：最小化到托盘；右键菜单包含 显示控制面板、显示/隐藏字幕条、实时翻译、开始/停止、开始录音/结束录音、快捷键设置、退出——已设置的快捷键会显示在对应条目右侧（如 `开始 / 停止  Ctrl+Alt+S`），未设置则不显示
- 关于：点击标题 LiveSub 打开关于页（标题旁显示版本号 `v0.1.0`），含软件名称/版本、致谢（开源库）与作者信息（wioponsen / wioponsen@gmail.com / https://wioponsen.github.io/）
- 全局快捷键：顶部开始行中部「快捷键设置」按钮打开设置页，可为 **开始 / 停止**、**开始录音 / 结束录音**、**显示字幕条**、**实时翻译** 4 个功能分别设置全局快捷键（Windows 用 `RegisterHotKey`，窗口在后台/最小化到托盘时也生效；非 Windows 回退为应用内快捷键）。**默认不绑定任何快捷键**，需要在设置页中主动录入（点击输入框后按组合键，如 `Ctrl+Alt+S`、`F9`；需带 Ctrl/Alt/Shift/Win 修饰键或 F1–F24 功能键；「清除」可取消）；保存后立即生效并写入 `settings.json` 的 `hotkey_*` 项，被其他程序占用时会提示并保留其余生效项；设置页的「推荐快捷键」按钮可一键填充推荐组合（开始/停止 `Ctrl+Alt+S`、开始录音/结束录音 `Ctrl+Alt+R`、显示/隐藏字幕条 `Ctrl+Alt+O`、实时翻译 `Ctrl+Alt+T`）

## 环境要求

- Windows 10/11
- Python 3.10+（推荐 3.11）
- NVIDIA 显卡（≥8GB 显存）可选：不装 CUDA 也能用 CPU 跑 `small` 模型

## 安装

```powershell
cd D:\Research\APP
python -m venv .venv
.venv\Scripts\activate

# 1) 安装依赖
pip install -r requirements.txt

# 2) 如果要用 GPU：安装 CUDA 运行时（faster-whisper / ctranslate2 需要）
#    NVIDIA 驱动已安装的前提下，pip 装 cuDNN/cuBLAS 的兼容版本即可：
pip install nvidia-cublas-cu12 nvidia-cudnn-cu12
```

> 若 `pip install PyAudioWPatch` 失败，可先装 [PyAudioWPatch 的 wheel](https://github.com/s0d3s/PyAudioWPatch/releases)，或退而使用 `pip install soundcard` 作为系统声音采集的备用实现（代码已支持）。麦克风采集用 `sounddevice`，无需额外步骤。

## 运行

```powershell
python run.py
```

首次点击「开始」时会自动下载模型到 `models\`。**默认模型目录就是程序目录下的 `models\`**（即 `D:\Research\APP\models\`）；设置(`settings.json`) 和字幕记录(`livesub.db`) 固定放在程序目录，不参与迁移。整个文件夹拷走即可迁到另一台电脑。模型目录也可以在界面底部用「迁移模型…」换到别的盘（见下文）。

| 模型 | 大小 | 说明 |
|---|---|---|
| `large-v3-turbo`（默认） | ~1.6GB | 精度与速度平衡最好 |
| `medium` | ~1.5GB | 显存更省 |
| `small` | ~0.5GB | CPU 也能实时 |
| NLLB-200 600M ct2 int8 | ~0.65GB | 翻译模型，自动下载 |

首次下载需要联网，之后完全离线。也可以手动把模型放到对应目录：
- `models\whisper-large-v3-turbo\{model.bin,tokenizer.json,vocabulary.json,...}`（HuggingFace: `mobiuslabsgmbh/faster-whisper-large-v3-turbo`）
- `models\nllb-200-distilled-600M-ct2-int8\{model.bin,sentencepiece.bpe.model,shared_vocabulary.txt,config.json,...}`（HuggingFace: `JustFrederik/nllb-200-distilled-600M-ct2-int8`）

### 模型目录与迁移

只有**模型**可以迁移；`livesub.db` 和 `settings.json` 固定保存在程序目录。

程序窗口底部显示 **模型目录**（下方一行还会标出程序目录），旁边有三个按钮：

- 「打开目录」：在资源管理器里打开当前模型目录。
- 「迁移模型…」：选择一个新的存放位置（默认定位到程序目录），模型会迁移到 `<所选目录>\models`（如果选的目录本身就叫 `models` 则直接用它）。**只迁移模型文件**，不会碰程序目录里的其它数据（代码、`.venv`、`docs`、`tmp` 等都不会被遍历）。迁移是**递归合并**：目标里已有的同名文件跳过不覆盖，缺失的照常迁过去。迁移后模型目录切到新位置（记录在程序目录的 `models_location.txt`）。
- 「从旧版目录迁移…」：检测到旧版本模型目录 `%LOCALAPPDATA%\LiveSub\models` 时才会出现，点击把它里面的模型**合并**到当前模型目录。

> 迁移不会在启动时自动执行；旧版目录只提示，点按钮才迁移。

## 使用说明

1. 选择音频来源：看视频/网课选「系统声音」；面对面/自己说话选「麦克风」；会议双方都说话选「两者」。
2. 选择源语言（默认自动检测）和「翻译为」。
3. 点击「开始」。
4. 打开「悬浮字幕条」卡片标题右侧的「显示字幕条」开关即可显示桌面悬浮字幕条（同一开关也是隐藏开关）：
   - 字幕条默认**锁定**：点击穿透，不接收鼠标（不会挡住你点下面的窗口），也不显示操作栏。
   - 在面板「悬浮字幕条」卡片**取消勾选「锁定字幕条」**后：可拖动字幕条（位置会记住），顶部出现操作栏——字号 A−/A+、原文/译文颜色圆点、锁定、关闭；滚轮也可调字号，Esc 隐藏。在字幕条顶部点「锁定」或在面板重新勾选「锁定字幕条」即可锁回。
   - 原文颜色 / 译文颜色在面板中分别设置（8 种预设，字幕条顶部操作栏也可选）。
5. 说话结束后点「字幕记录」卡片右下角的「导出字幕」（在「清空当前记录」旁边）可保存为 SRT/TXT/Markdown/JSON。
6. 全局快捷键：点顶部「快捷键设置」，在弹窗中为「开始 / 停止」「开始录音 / 结束录音」「显示字幕条」「实时翻译」录入组合键（默认全部未设置；点输入框后直接按组合键，「清除」可取消；也可点「推荐快捷键」一键填充推荐组合，再按需微调；「确定」后立即生效并保存）。
7. 关闭面板窗口 = 最小化到托盘；托盘右键可退出。

## 目录结构

```
APP/
├── run.py                       # 入口
├── requirements.txt
├── models/                      # 模型（首次运行自动下载；可用界面“迁移模型…”换位置）
├── settings.json / livesub.db   # 设置、字幕记录（运行时生成）
├── huggingface_mirrors.txt      # HuggingFace 镜像配置（内置 hf-mirror.com，可追加）
├── docs/方案设计.md
├── livesub/
│   ├── config.py                # 路径、默认设置、语言/模型映射
│   ├── audio/
│   │   ├── capture.py           # WASAPI loopback + 麦克风采集，重采样到 16k
│   │   └── vad.py               # Silero VAD (ONNX)
│   ├── asr/whisper_engine.py    # faster-whisper 封装
│   ├── translate/nllb.py        # NLLB CTranslate2 封装（含长句分句翻译、模型下载）
│   ├── core/
│   │   ├── pipeline.py          # 采集→VAD 断句（可合并）→ASR→翻译 线程编排
│   │   ├── bus.py               # Qt 信号总线 AppController
│   │   ├── hotkeys.py           # 全局快捷键（Win32 RegisterHotKey / Qt 回退）
│   │   ├── download.py          # 模型下载进度追踪（tqdm_class → UI 进度条）
│   │   ├── recorder.py          # 录音 WAV 写入、混音
│   │   └── models.py            # SubtitleSegment
│   ├── storage/store.py         # SQLite + 导出
│   └── ui/                      # 主面板 / 悬浮字幕条 / 托盘 / 样式
└── tests/
    ├── test_units.py            # 下混、长句切分、配置路径单元测试
    ├── test_store.py            # 存储/导出单元测试
    ├── test_hotkeys.py          # 快捷键解析/管理器/对话框/主窗口集成测试
    ├── test_download_progress.py # 模型下载进度追踪 + 进度条 UI 测试
    ├── test_pipeline_e2e.py     # 用合成语音跑全链路回归
    └── fixtures/sample_en.wav   # 3 句英文合成语音
```

## 测试

```powershell
# 不依赖模型/网络的单元测试（下混、长句切分、配置路径）
python tests/test_units.py
python tests/test_store.py
python tests/test_hotkeys.py
python tests/test_download_progress.py

# 全链路离线回归：VAD 断句→识别→翻译→落库→导出（需要已下载 small 模型与 NLLB）
python tests/test_pipeline_e2e.py
```

## 常见问题

| 现象 | 处理 |
|---|---|
| 启动后提示「未找到可用的 WASAPI loopback 输出设备」 | 确认系统有正在工作的扬声器/耳机；或改用「麦克风」；或安装 `soundcard` 作为备用 |
| GPU 未启用 / 报 cuDNN 错误 | 确认装了 `nvidia-cublas-cu12 nvidia-cudnn-cu12`；程序会自动回退 CPU，也可在面板把「运行设备」设为 CPU 用 small 模型 |
| 字幕有延迟 | GPU 上用 `large-v3-turbo` 一般 1–2s；调小「断句静音」可更快出句；确认「运行设备」是自动/GPU |
| 一句话总被切成几段 / 长句只翻一半 | 新版已修复系统声音下混 bug 与 NLLB 长句截断；若说话中换气停顿仍把句子切断，把「句子合并窗口」调到 800–1500ms；「断句静音」也可增大到 800–1000 |
| 听外放时麦克风重复识别 | 外放时选「系统声音」即可；用麦克风时建议戴耳机，或不要同时选「两者」 |
| 翻译为空 | 翻译模型还在后台加载（几秒），稍等即可；或查看面板底部进度文字 |
| 首次下载很慢 / 官网无法访问 | 程序会自动回退到镜像 `https://hf-mirror.com`（可在程序目录 `huggingface_mirrors.txt` 追加镜像，见下文「HuggingFace 镜像」）；下载进度条右侧的 ✕ 可中断；也可手动下载模型放到对应目录（见上） |
| 想临时强制 CPU | 设置环境变量 `LIVESUB_FORCE_CPU=1` 后启动 |
| 模型目录 | 默认为 `D:\Research\APP\models\`；在界面底部可查看/迁移；可用环境变量 `LIVESUB_MODELS_DIR` 覆盖；迁移后的位置记录在程序目录的 `models_location.txt` |
| 数据库 / 设置 | `livesub.db`、`settings.json` 固定保存在程序目录（`LIVESUB_DATA_DIR` 可覆盖整个数据根目录，测试/便携用） |
| 旧版模型（`%LOCALAPPDATA%\LiveSub\models`）怎么迁到程序目录 | 底部「从旧版目录迁移…」按钮（检测到旧模型目录时出现），它会递归合并模型，已有同名文件不会覆盖 |

## 打包（可选）

推荐直接使用项目自带的 `LiveSub.spec`（PyInstaller 单目录 onedir 包，需在装了依赖的 venv 里执行）：

```powershell
pip install pyinstaller

# 初次打包
pyinstaller --noconsole --windowed --name LiveSub --add-data "livesub;livesub" run.py

# 后续
pyinstaller LiveSub.spec --noconfirm
```

产物为 `dist\LiveSub\LiveSub.exe`（+ `_internal\`，勿单独拷走 exe）。`LiveSub.spec` 已处理：

- **silero-vad 的 ONNX 数据**（`collect_data_files('silero_vad')`）与常用 hiddenimports，避免打包版 VAD 退化为能量阈值；
- **排除 torch / torchaudio 等用不到的大包**（CTranslate2 推理不需要 torch），包体小很多；
- `console=False` 无控制台模式：`run.py` 在入口处把 `sys.stdout/sys.stderr` 兜底到 `os.devnull` 并关闭 HF 进度条，避免首次下载模型时第三方 tqdm 写 `None` 报 `'NoneType' object has no attribute 'write'`。

**程序目录约定（打包版）**：`livesub.db`、`settings.json`、`models\`、`record\`、`huggingface_mirrors.txt` 都在 **exe 同级目录**（即 `dist\LiveSub\`），不会落在 `_internal\` 里。首次运行点「开始」会自动下载模型；也可以把已下载好的 `models\` 整个拷到 `dist\LiveSub\models\`，离线直接用。模型下载时主界面左下角日志区会显示下载进度条（模型名、HuggingFace 网址、已下载/总大小、百分比），进度条右侧有 **✕ 中断按钮**，点击会立即打断当前模型下载并停止本次「开始」流程（不会回退到镜像重新下载，需要时重新点「开始」即可）。

> 注意：`--onefile` 模式不推荐（每次启动解包到临时目录、模型缓存不持久、启动慢），请用 onedir 模式。

## HuggingFace 镜像（模型下载）

首次使用需要从 HuggingFace 下载模型。若官方站 `https://huggingface.co` 无法访问，程序会自动回退到镜像站点下载。

镜像配置在程序目录的 **`huggingface_mirrors.txt`**（源码运行 = 项目根目录 `D:\Research\APP\huggingface_mirrors.txt`；打包版 = exe 同级目录）。格式：一行一个镜像地址，`#` 开头为注释，按顺序尝试；文件不存在时程序会自动生成带内置镜像的模板：

```
# HuggingFace 镜像网站配置（一行一个，按顺序尝试；# 开头为注释）
https://hf-mirror.com
```

- 内置镜像：`https://hf-mirror.com`（`config.HF_BUILTIN_MIRROR`）。
- 追加镜像：在文件里另起一行写上地址即可（如 `https://mirror.example.com`），保存后下次下载生效。
- 下载顺序：先试官方站，失败再依次尝试文件里列出的镜像；当前使用的站点（网址 / `镜像 https://hf-mirror.com` 标注）会显示在下载进度区。
- 若官方站可达但很慢/超时，同样会自动回退到镜像；无法手动跳过官方站（官方站始终先试）。
