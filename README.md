# MapleStory AutoBot

Windows 本地屏幕识别 + 模拟键鼠的《冒险岛怀旧服》自动挂机控制器（v0.1.0 技术预览）。

> **重要警示**
>
> 本项目不是官方工具，与 Nexon / Wizet / 游戏运营方没有任何关联。自动操作通常违反游戏服务条款，可能导致角色进入小黑屋、被处罚或封号。本项目**不保证不被检测、不被测谎仪命中或不被处罚**；测谎处理、拟人化和反检测措施都只是尽力而为。请只在你有明确授权的测试环境中使用，并自行承担全部风险。  
> 发布或商业使用前，请先阅读 [docs/BOUNDARIES.md](docs/BOUNDARIES.md) 和 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。

English summary: a Windows-only, screenshot-and-input research prototype for one specific MapleStory Classic-style map and client layout, with a Tkinter control-room dashboard. It is not a general-purpose bot. Automation may violate the game's terms of service. EasyMaple is not included because its upstream repository had no root LICENSE. No repository-wide license has been selected yet.

## 它能做什么

- 截屏读取 2049×1152 游戏客户端，识别 HP/MP/EXP 条、小地图角色点、角色名牌，以及同层的紫色章鱼和蓝色蘑菇。
- 基于角色当前状态持续决策：红蓝药、坐下恢复、追踪/攻击、X/C 技能、Ctrl 普攻、换层、拾取和短暂停。
- 默认按住 X/C 利用游戏内攻速自动连发，并至少保持 0.7 秒再切换；技能耗尽后按配置回退到 Ctrl。
- 在攻击距离外没有怪物时自动按 Z 拾取，每次发送 6 次短促 Z 键、两次拾取动作约间隔 0.45 秒。
- 每 60 秒（可在面板调整）执行一次整层定时拾取：按平台宽度居中扫描 **80%**（默认，可在“阈值设置”调整），左右各留等比例安全边距，避免走到边缘被怪物撞下平台；沿途按 Z，并周期性跳跃、在警示 A 字架（黄黑施工围挡）上补拾。更早的“路过顺手 Z”机会式 pickup 同时保留。公开玩家实测的掉落物消失时间约为 2–3 分钟（随版本/服务器不同），默认 60 秒留出余量；调研见 [docs/DROP_TIMING.md](docs/DROP_TIMING.md)。
- 在 `金银岛 / 堕落主义` 地图上自动在第二、三层之间切换（第二层 → 第三层用下键 + Alt 直接下跳），并带顶层下降、掉层恢复。
- 红药耗尽且 HP 偏低时，用下键 + Alt 下落到最底层无怪平台坐下休息；会一直坐到 HP 和 MP 都回到 100% 才起身返回战斗，休息过程中不再周期性起身试药或按短计时器中断。满血满魔后会重新允许尝试红药（如已补货）；若三次仍确认不到回复，会再次进入底层休息。
- 正常打怪时默认每 4 分钟按一次数字键 `1` 维持防御 buff；坐下休息和游戏失焦期间不会按键。
- 面板顶部“阈值设置”可调红药/蓝药阈值（默认 50% / 0%）以及防御 buff、换层、定时拾取等重复周期；由本版面板启动的任务通过 `--settings` 实时读取设置，旧任务需重启一次。
- 聊天助手：面板“聊天设置”可填写 DeepSeek API 密钥；程序用 OCR 读取底部普通同地图聊天（忽略喇叭、系统消息和自己的发言），让 DeepSeek 生成通常只有几个字、硬上限 100 字符的回复，并自动按 Enter、输入、Enter。发送者和聊天内容会传给 DeepSeek，回复按 API 用量计费，默认只处理启动之后的新消息。
- 自动接受组队邀请：用 Windows OCR 找到带“邀请/组队”语义的确认窗口后点击“确定”；可在“聊天设置”里单独关闭。详细的配置、隐私和限制见 [docs/CHAT_ASSISTANT.md](docs/CHAT_ASSISTANT.md)。
- 永久文本记录：每次实际调用 DeepSeek 的聊天会追加到 `bot/logs/chat_history.log`（时间、玩家、原文、回复或错误）；每次自动接受组队会追加到 `bot/logs/party_accepts.log`（时间、累计次数、点击位置）。它们不受截图上限影响、不自动轮转，也不进入 Git/发布包。
- 截图默认改为**事件触发**（启动、升级、换层失败、恢复/下降失败、测谎等）；周期截图间隔可在“阈值设置”填入（0 为关闭）。`bot/captures` 图片总大小超过上限（默认 256 MB，可调）时自动删除最早截图，并至少保留最新一张；已有目录会在新版任务保存启动截图时按上限清理。
- 测谎仪准备弹窗检测；可选地接入 EasyMaple 运动模型自动跟随透明图形；成功后识别模态提示并点击“确认”，失败时保存证据并安全停机。
- 拟人化：随机动作/药水冷却、换层停留与空层切换抖动、安全间隙短暂停、定期轻微鼠标移动。
- 本地上提权桥接器：游戏以管理员运行时负责发送输入；仅监听 `127.0.0.1`，默认只允许启动 `bot/run_bot.py`。
- 双击 `StartBot.cmd` 打开 **Night Orchard 控制面板**：一键启动/停止/强制结束、运行状态与遥测、任务历史、实时日志、阈值/聊天设置、环境自检、名牌截取和返回游戏。

详细行为、参数和限制见 [docs/FEATURES.md](docs/FEATURES.md)；支持矩阵和风险见 [docs/BOUNDARIES.md](docs/BOUNDARIES.md)。

## 控制面板

![Night Orchard 控制面板预览（演示数据）](docs/assets/dashboard-preview.png)

*界面预览使用 `--demo` 合成数据，不包含真实账号或当前任务日志。*

控制面板是随 Windows 标准 Python 安装提供的 Tkinter 单窗口应用，不增加额外 GUI 依赖。界面主题命名为 **Night Orchard**：苔绿黑底、酸橙行动色、琥珀警报色，自绘四芒星图标、等宽数据字体和实时信号曲线。顶部显示管理员桥、游戏客户端、测谎求解组件和名牌模板的链路状态，并提供“阈值设置”“聊天设置”和“返回游戏”；中间是遥测、任务历史和运行日志；底部提供环境自检、名牌截取、日志文件夹与应用边界入口。

任务运行时打开面板，本版控制器会通过会话互斥体识别“操作者在管理”状态，不再自动把游戏抢回前台，面板可稳定停在前台；关闭面板后恢复自动焦点恢复。旧版本已经启动的任务需要重启一次才能获得这个行为。

## 快速开始

要求 Windows 10/11 x64、带 Tk 的标准 Python 3.10–3.12（64 位，建议使用 python.org 安装包）。本版是**源码发行版**，不附带签名 EXE、虚拟环境或游戏录屏。

```powershell
git clone <你的仓库地址> MapleStoryAutoBot
cd MapleStoryAutoBot
```

准备游戏（管理员启动、窗口标题 `冒险岛怀旧服`、1366×768 逻辑分辨率 + 150% 显示缩放、指定键位和地图；详见 [docs/SETUP.md](docs/SETUP.md)），然后双击仓库根目录的 `StartBot.cmd`：

- 面板第一次打开时若缺少 `.venv` 或核心依赖，会自动安装；缺少名牌模板时，点击“启动挂机”会提示直接进入截取流程；
- 双击只打开控制面板，不会自动开始任务；点击 **启动挂机** 即一键开始，管理员桥未启动时会请求 UAC；
- 顶部“阈值设置”可修改红药/蓝药阈值与重复动作周期；设置保存到本地 `bot\tuning.json`（不进入 Git/发布包）。由新版面板启动的任务会实时读取，较早启动的任务需要重启一次；
- “阈值设置”里还可调整整层扫描比例（默认 80%）、周期截图间隔和截图空间上限；默认周期截图为关闭（仅事件截图），上限 256 MB；
- 顶部“聊天设置”可填写 DeepSeek API Key、开关自动回复/自动接受组队邀请；配置保存在 `bot\chat_settings.json`（不进入 Git/发布包，密钥明文保存在本机）。API 回复和聊天/组队 OCR 需要 `requirements.txt` 中的 RapidOCR/Windows OCR 依赖，首次运行或旧环境建议重新执行 `scripts\setup.ps1`；
- 启动成功后面板会自动把游戏切回前台。关闭面板不会停止任务；游戏失焦时输入会暂停，面板顶部会显示原因并提示“返回游戏”；
- 面板页脚提供环境自检、名牌截取、日志文件夹和应用边界入口；`StartBot.cmd -CheckOnly` 仍可用于纯命令行预检。

需要手动准备或不用面板直接启动时：

```powershell
# 创建虚拟环境并安装依赖
powershell -ExecutionPolicy Bypass -File .\scripts\setup.ps1

# 角色名牌包含自己的角色名，必须先截取；仓库不附带个人名牌模板
.\.venv\Scripts\python.exe .\tools\capture_nameplate.py

# 检查依赖、模板、游戏窗口和捕获尺寸
.\.venv\Scripts\python.exe .\tools\check_setup.py

# 无面板直接启动（会按需创建环境/截取名牌并请求 UAC）
powershell -ExecutionPolicy Bypass -File .\scripts\oneclick.ps1
```

停止方式：控制面板中的“停止挂机”、游戏内按 `F9`，或在仓库根目录创建空的 `bot\STOP` 文件。

## 测谎仪自动处理（可选组件）

`bot\lie_handler.py` 默认会检测测谎仪。自动跟随透明图形的运动模型来自 EasyMaple，但该仓库在调研时**没有根 LICENSE**，因此本项目不包含它的源码或模型权重。要启用自动求解：

1. 阅读并自行判断 [docs/LIE_DETECTOR.md](docs/LIE_DETECTOR.md) 中关于许可和风险的部分；
2. 自行把 EasyMaple 的检测代码和 `lie_detector_motion.pt` 放到 `third_party\easymaple`（或设置 `MAPLE_LIE_REF_ROOT`）；
3. 按该文档安装 CPU 版 PyTorch。

**不安装 EasyMaple 时**，核心挂机仍可运行，但测谎仪触发时自动求解不可用，程序会保存证据并安全停机，不会假装通过后继续盲打。安装后仍需遵守其许可条件，且完整线上成功也始终是概率性的。

## 测试与发布

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe .\scripts\build_release.py
```

当前仓库包含 63 项可离线运行的测试，重点覆盖策略、整层定时拾取／居中扫描范围／路过拾取、截图存储上限清理、共享阈值校验与运行中重载、聊天设置校验/API 请求长度与密钥隔离、聊天 API／组队接受文本日志、普通聊天提取与组队邀请按钮检测、桥接器安全、控制面板数据格式、面板互斥与焦点保护、下跳／满血满魔休息／防御 buff、启动器文件和缺失模板时的启动保护。测谎求解器的离线/实机验证记录见 [docs/LIE_DETECTOR.md](docs/LIE_DETECTOR.md)；掉落物消失时间调研见 [docs/DROP_TIMING.md](docs/DROP_TIMING.md)；原始录屏、日志和截图不随仓库分发。

## 仓库结构

```text
assets/           自绘 Night Orchard 应用图标
bot/              运行时代码、管理员桥和两个通用测谎 UI 模板
tools/            名牌模板截取、环境检查、Night Orchard 控制面板
scripts/          安装、双击启动引导、无面板启动、源码发布包构建
tests/            可公开运行的离线测试
docs/             功能、边界、安装、聊天助手、测谎、掉落物与触发机制调研；assets/ 为演示数据预览图
third_party/      可选的第三方依赖说明（不含 EasyMaple）
```

本仓库只包含自动挂机控制器；不包含旧的“枫岛练级助手”桌面端、账号/支付服务和用户录屏。

## 许可

仓库所有者**尚未选择开源许可证**。在添加明确的 `LICENSE` 之前，默认保留所有权利；请先决定许可证（例如 MIT 或 Apache-2.0），再公开分发。  
EasyMaple 不在本仓库中，且其自身缺少根目录 LICENSE；游戏界面模板与商标说明见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。发布清单见 [docs/PUBLISHING.md](docs/PUBLISHING.md)。
