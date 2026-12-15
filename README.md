# MapleStory AutoBot

Windows 本地屏幕识别 + 模拟键鼠的《冒险岛怀旧服》自动挂机控制器（v0.1.0 技术预览）。

> **重要警示**
>
> 本项目不是官方工具，与 Nexon / Wizet / 游戏运营方没有任何关联。自动操作通常违反游戏服务条款，可能导致角色进入小黑屋、被处罚或封号。本项目**不保证不被检测、不被测谎仪命中或不被处罚**；测谎处理、拟人化和反检测措施都只是尽力而为。请只在你有明确授权的测试环境中使用，并自行承担全部风险。  
> 发布或商业使用前，请先阅读 [docs/BOUNDARIES.md](docs/BOUNDARIES.md) 和 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。

English summary: a Windows-only, screenshot-and-input research prototype for one specific MapleStory Classic-style map and client layout. It is not a general-purpose bot. Automation may violate the game's terms of service. EasyMaple is not included because its upstream repository had no root LICENSE. No repository-wide license has been selected yet.

## 它能做什么

- 截屏读取 2049×1152 游戏客户端，识别 HP/MP/EXP 条、小地图角色点、角色名牌，以及同层的紫色章鱼和蓝色蘑菇。
- 基于角色当前状态持续决策：红蓝药、坐下恢复、追踪/攻击、X/C 技能、Ctrl 普攻、换层、拾取和短暂停。
- 默认按住 X/C 利用游戏内攻速自动连发，并至少保持 0.7 秒再切换；技能耗尽后按配置回退到 Ctrl。
- 在攻击距离外没有怪物时自动按 Z 拾取，每次发送 6 次短促 Z 键、两次拾取动作约间隔 0.45 秒。
- 在 `金银岛 / 堕落主义` 地图上自动在第二、三层之间切换，并带顶层下降、掉层恢复。
- 测谎仪准备弹窗检测；可选地接入 EasyMaple 运动模型自动跟随透明图形；成功后识别模态提示并点击“确认”，失败时保存证据并安全停机。
- 拟人化：随机动作/药水冷却、换层停留与空层切换抖动、安全间隙短暂停、定期轻微鼠标移动。
- 本地上提权桥接器：游戏以管理员运行时负责发送输入；仅监听 `127.0.0.1`，默认只允许启动 `bot/run_bot.py`。

详细行为、参数和限制见 [docs/FEATURES.md](docs/FEATURES.md)；支持矩阵和风险见 [docs/BOUNDARIES.md](docs/BOUNDARIES.md)。

## 快速开始

要求 Windows 10/11 x64、Python 3.10–3.12（64 位）。本版是**源码发行版**，不附带签名 EXE、虚拟环境或游戏录屏。

```powershell
git clone <你的仓库地址> MapleStoryAutoBot
cd MapleStoryAutoBot
powershell -ExecutionPolicy Bypass -File .\scripts\setup.ps1
```

准备游戏（管理员启动、窗口标题 `冒险岛怀旧服`、1366×768 逻辑分辨率 + 150% 显示缩放、指定键位和地图；详见 [docs/SETUP.md](docs/SETUP.md)），然后**双击仓库根目录的 `StartBot.cmd`**：

- 如果 `.venv` 或名牌模板缺失，会自动完成首次安装/名牌截取；
- 运行环境检查，随后请求 UAC 启动或复用管理员桥并提交挂机任务；
- 启动失败时窗口会暂停显示错误；`StartBot.cmd -CheckOnly` 只检查环境，不请求 UAC、不启动任务。

如需分步执行或确认每一步，也可以手动运行：

```powershell
# 1) 角色名牌包含自己的角色名，必须先截取；仓库不附带个人名牌模板
.\.venv\Scripts\python.exe .\tools\capture_nameplate.py

# 2) 检查依赖、模板、游戏窗口和捕获尺寸
.\.venv\Scripts\python.exe .\tools\check_setup.py

# 3) 启动（会请求 UAC 启动管理员桥）
powershell -ExecutionPolicy Bypass -File .\scripts\start.ps1
```

停止：游戏内按 `F9`，或在仓库根目录创建空的 `bot\STOP` 文件。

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

当前仓库包含 16 项可离线运行的测试，重点覆盖策略、拾取连按、桥接器安全、启动器文件和缺失模板时的启动保护。测谎求解器的离线/实机验证记录见 [docs/LIE_DETECTOR.md](docs/LIE_DETECTOR.md)；原始录屏、日志和截图不随仓库分发。

## 仓库结构

```text
bot/              运行时代码、管理员桥和两个通用测谎 UI 模板
tools/            名牌模板截取、环境检查
scripts/          安装、双击启动辅助脚本、源码发布包构建
tests/            可公开运行的离线测试
docs/             功能、边界、安装、测谎与触发机制调研
third_party/      可选的第三方依赖说明（不含 EasyMaple）
```

本仓库只包含自动挂机控制器；不包含旧的“枫岛练级助手”桌面端、账号/支付服务和用户录屏。

## 许可

仓库所有者**尚未选择开源许可证**。在添加明确的 `LICENSE` 之前，默认保留所有权利；请先决定许可证（例如 MIT 或 Apache-2.0），再公开分发。  
EasyMaple 不在本仓库中，且其自身缺少根目录 LICENSE；游戏界面模板与商标说明见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。发布清单见 [docs/PUBLISHING.md](docs/PUBLISHING.md)。
