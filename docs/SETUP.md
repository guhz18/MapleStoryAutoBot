# 安装与运行

本版是 Windows 源码发行版，经过验证的环境见 [BOUNDARIES.md](BOUNDARIES.md)。不按本文准备环境时，程序会因窗口标题、捕获尺寸、HUD 坐标、键位或模板不匹配而无法正常工作。

## 1. 安装 Python 与依赖

需要 Windows 10/11 x64 和 Python 3.10–3.12（64 位；验证环境为 3.10.5）。建议使用官方安装器并勾选 `Add python.exe to PATH`；控制面板需要标准 Python 自带的 Tkinter（python.org 安装包默认包含）。然后在仓库根目录运行：

```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\setup.ps1
```

脚本会在仓库根目录创建 `.venv` 并安装 `requirements.txt`（包含聊天/组队 OCR 所需的 RapidOCR、ONNX Runtime 和 Windows WinRT OCR 桥接包）。没有 `-WithLieSolver` 开关时不会下载 PyTorch。

也可以跳过本节的首次手动安装：第一次双击 `StartBot.cmd` 时，它会自动检测并运行同一安装脚本，然后再打开控制面板。

需要测谎仪自动跟随求解器时，可先安装 PyTorch CPU 版：

```powershell
.\.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cpu
```

或使用 `setup.ps1 -WithLieSolver`。EasyMaple 源码/权重**不会自动下载**，原因见 [LIE_DETECTOR.md](LIE_DETECTOR.md)。
同一 PyTorch 安装也用于可选的 RL 战斗/训练；也可直接安装 `requirements-rl.txt`。RL 默认关闭，不安装不影响旧版挂机。

## 2. 准备游戏环境

本版只针对以下配置做过实测：

- 游戏客户端以管理员身份运行；窗口标题为 `冒险岛怀旧服`，窗口类为 `UnityWndClass`。
- 客户端逻辑分辨率 1366×768，Windows 显示缩放 150%，抓屏尺寸因此为 **2049×1152**。HUD、地图和模板坐标都按此尺寸校准。
- 地图为 `金银岛 / 堕落主义`，角色为已验证的 32 级战士和对应技能。其他地图、职业、分辨率或 UI 版本未支持。
- 游戏界面语言为当前中文版本；不匹配时模板识别会失败。通用测谎模板已附带，但仍需先在自己的客户端上确认匹配。
- 进入地图后，角色要有名字牌，小地图可见，角色周围没有遮挡 UI 的大窗口或弹窗。不要最小化游戏。
- 控制器可在面板“键位设置”中配置它要按的逻辑键位，但**不会修改游戏客户端内部的键位绑定**；游戏内设置必须与下表/你在“键位设置”中的选择一致。以下是默认值：

| 动作 | 键位 |
|---|---|
| 向左/右/上/下移动 | ← / → / ↑ / ↓ |
| 跳跃 | Alt |
| 普通攻击 | Ctrl |
| 强力攻击 X | X |
| 群体攻击 C | C |
| 拾取 | Z |
| 红药 | Delete |
| 蓝药 | Insert |
| Buff | 默认“防御”buff 在数字键 1，每 4 分钟；可在“键位设置”中配置多个 Buff、各键位和各周期 |
| 坐下/站起 | `=` |
| 手动停止自动挂机 | F9 |

注：F9 是控制器自身的停止键，通过全局按键状态读取。X/C 以游戏内允许的攻速连发，依赖“按住”行为；键位或技能消耗与验证版不同会导致策略失误。红药默认在 HP ≤ 50% 时喝，蓝药默认在 MP ≤ 0% 时喝；两个阈值与各循环周期在“阈值设置”中修改，Buff 的键位/周期在“键位设置”中修改。聊天自动回复与自动接受组队邀请在“聊天设置”中配置，详见 [CHAT_ASSISTANT.md](CHAT_ASSISTANT.md)。

## 3. 创建角色名牌模板

角色名牌包含你自己的角色名，仓库必须不包含它。保持角色可见、名字牌没有被聊天框或其他 UI 遮挡，在仓库根目录运行：

```powershell
.\.venv\Scripts\python.exe .\tools\capture_nameplate.py
```

程序等待 3 秒抓取游戏客户区并打开选择窗口：

1. 只框选**名字文字**本身（白字及其紧贴的深色背景），不要包含角色身体、称号或旁边的 UI；
2. 按 Enter 确认，模板保存为 `bot\nameplate.png`（灰度图）。

也可以对已有的 2049×1152 客户端截图做离线截取：

```powershell
.\.venv\Scripts\python.exe .\tools\capture_nameplate.py --image .\my-client.png --output .\bot\nameplate.png
```

不要缩小或放大截图；模板必须与抓屏比例相同。若游戏窗口为其他尺寸，程序会警告，自动挂机不支持该配置。

## 4. 检查环境

保持游戏启动，在仓库根目录执行：

```powershell
.\.venv\Scripts\python.exe .\tools\check_setup.py
```

它检查 Python 版本、核心依赖、模板文件、可选 EasyMaple/PyTorch，以及游戏窗口和捕获尺寸。必须输出 `Setup check: READY` 才适合开始。缺少名牌时按提示先执行上一步。

## 5. 启动与停止

### 控制面板（推荐）

在仓库根目录双击 `StartBot.cmd`。流程是：

1. 如果 `.venv` 不存在或核心依赖未安装，自动运行 `scripts\setup.ps1`（首次需要联网）；
2. 用 `.venv\Scripts\pythonw.exe` 打开 Night Orchard 控制面板。**双击本身不会自动开始挂机**；
3. 在面板中点击 **启动挂机**：检查名牌/模板/游戏窗口，运行完整环境自检；需要时请求 UAC 启动管理员桥，确认没有已有任务后提交 `bot/run_bot.py`；
4. 提交成功后面板自动把游戏切回前台。游戏失焦时控制器会暂停输入，面板会显示原因。

控制面板提供：

- **实时链路**：管理员桥、游戏客户端（尺寸与前台状态）、可选测谎求解组件、名牌模板；
- **01 / 实时遥测**：HP/MP、动作、楼层、同层目标数和数据新鲜度；
- **任务队列**：最近任务的运行/退出状态，点击任务切换日志；
- **运行日志**：最近 80 行、带时间戳与颜色分级；页脚可打开完整日志文件夹；
- **阈值设置**：顶部入口打开红/蓝药阈值、循环周期、整层扫描比例（默认 80%，左右各留 10% 安全边距）、周期截图间隔和截图空间上限编辑窗口；保存到本地 `bot\tuning.json`。新版面板启动任务时自动传 `--settings`，控制器会读取修改并应用；旧任务需重启一次。该文件已在 `.gitignore` 中排除，不进入发布包；
- **键位设置**：顶部入口配置方向、跳跃、普通/强力/群体攻击、红/蓝药、拾取、坐下和多个 Buff（名称/键位/独立周期）；保存到本地 `bot\keybinds.json`（已忽略）。面板启动任务时自动传 `--keybinds`，运行中的新版任务会先释放旧键位再实时切换；旧任务需重启一次。若游戏内键位与这里不一致，按键不会产生预期效果；
- **聊天设置**：顶部入口填写 DeepSeek API Key 并开关自动回复/自动接受组队邀请；保存到本地 `bot\chat_settings.json`（明文 Key，已排除出 Git/发布包）。面板启动任务时自动传 `--chat-settings`；未填写 Key 时自动回复不会发起 API 请求。需要联网和有效 API 额度，完成设置步骤见 [CHAT_ASSISTANT.md](CHAT_ASSISTANT.md)；
- **环境自检 / 截取名牌**入口；启动失败或缺失名牌时给出可操作提示；
- **停止挂机**：写入 `bot\STOP` 让任务安全退出；若超过 8 秒仍未退出会启用“强制结束”；
- 关闭面板**不会停止任务**。若任务在跑，关闭时会询问是否先返回游戏；直接切走窗口导致的失焦会暂停输入，点“返回游戏”恢复。
- 面板打开期间会持有“操作者正在管理”的会话标记；本版控制器因此不会自动把游戏抢回前台，面板可以稳定停在前台。关闭面板后恢复自动焦点恢复；由旧版代码启动的任务需要重启一次才能获得这个保护。

只做终端环境检查（不打开面板）：

```powershell
.\StartBot.cmd -CheckOnly
```

面板的命令行等价启动方式：

```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\oneclick.ps1
```

无面板脚本会：

1. 检查 `.venv`；缺失时运行 `scripts\setup.ps1`；
2. 名牌模板缺失时运行截取工具（需要先打开游戏并保持角色可见）；
3. 运行环境检查，检查通过后请求 UAC 启动/复用管理员桥并提交任务。

也可以使用 `scripts\start.ps1`（要求 `.venv`、名牌和模板已经准备好）通过管理员桥直接启动，不经过控制面板。

停止方式（任选）：

- 在控制面板点击 **停止挂机**；
- 在游戏内按 **F9**；
- 在仓库根目录创建空文件 `bot\STOP`（下一次主循环检查时退出）；
- 用 `bot\admin_client.py list` 找到任务 id，再执行 `bot\admin_client.py kill <id>`。

停止后可用以下命令确认管理员桥和任务状态：

```powershell
.\.venv\Scripts\python.exe .\bot\admin_client.py ping
.\.venv\Scripts\python.exe .\bot\admin_client.py list
```

自定义参数不要手改源码，先看 `python bot\run_bot.py --help`，然后通过管理员桥启动：

```powershell
.\.venv\Scripts\python.exe .\bot\admin_client.py run bot/run_bot.py --no-humanize --floor-dwell 45
```

如果手动任务也要跟随面板保存的阈值/周期，在命令末尾加 `--settings bot\tuning.json`；要使用聊天/组队功能，加 `--chat-settings bot\chat_settings.json`。面板本身会自动传入这两个参数。设置文件的读写、范围校验和失败保留逻辑见 [FEATURES.md](FEATURES.md) 与 [BOUNDARIES.md](BOUNDARIES.md)。

当前发布版的 `bot/admin_bridge.py` 默认只允许通过桥启动 `bot/run_bot.py`。不要将桥端口或 `admin_token.txt` 暴露给其他人。

## 6. 可选：测谎仪自动跟随

测谎仪准备弹窗检测默认开启，自动求解需要另外获取 EasyMaple。请阅读 [LIE_DETECTOR.md](LIE_DETECTOR.md) 并确认其许可条件后，在该仓库根目录执行：

```powershell
git clone --depth 1 --filter=blob:none --sparse --branch mainline https://github.com/wanliAlex/easymaple.git third_party\easymaple
git -C third_party\easymaple sparse-checkout set src/easymaple/detection assets
.\.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cpu
```

`third_party\easymaple` 在 `.gitignore` 中被忽略，发布构建不会打包它。也可把现有 EasyMaple 检出放到其他位置，并设置环境变量 `MAPLE_LIE_REF_ROOT`。

不带 EasyMaple 时，核心自动挂机仍可运行；测谎仪出现时会保存证据并安全停机，而不是继续盲打。其他可选路径：

- `MAPLE_LIE_SUCCESS_TEMPLATE`：替换成功提示蓝色面板模板（默认 `bot/lie_success_dialog.png`）。
- `--lie-popup-template`：替换测谎准备弹窗标题模板（默认 `bot/lie_detector.png`）。

## 7. 日志、状态与测试

运行时产生：

- `bot\live_status.json`：最近一次观察与决策，便于诊断；
- `bot\live_history.csv`：状态历史；
- `bot\logs\`：管理员桥任务日志；
- `bot\logs\chat_history.log`：每次实际调用 DeepSeek 的聊天文本记录（时间、玩家名、收到的消息、回复/错误状态）；`bot\logs\party_accepts.log`：自动接受组队的文本记录（时间、累计次数、点击坐标）。两个文件追加写入、不自动轮转，也不受截图上限影响；
- `bot\captures\`：事件截图（启动、升级、换层失败、恢复/下降失败、测谎证据等）和可选的周期截图。周期间隔默认 0（仅事件）；`bot\captures` 内图片总大小超过上限（默认 256 MB）后，会从最早的图片开始自动删除，至少保留最新一张。
- 可选 RL 训练数据/模型（`--rl-expert-dir`、`--rl-record-dir`、`--rl-policy`）默认保存到你指定的目录；仓库内的 `bot\rl_data` / `bot\rl_models` 和 `bot\keybinds.json` 已被忽略，几十 MB 的日常训练直接放这里（目录说明见 `bot\rl_models\README.md`）。只有 GB 级数据集再移到仓库外的大容量盘。`summary_*.json` 含本轮击杀、HP 损失和安全打断信息。

控制面板自己的异常栈写入 `bot\logs\dashboard.log`。它不会记录管理员桥 token；聊天设置日志不记录 API Key。

这些文件包含角色名、聊天内容和游戏画面，已在 `.gitignore` 中排除。不要公开上传；`bot\chat_settings.json` 含明文 API Key，同样不要上传。启用聊天自动回复时，当前普通聊天的发送者名与内容会发送给 DeepSeek API。截图清理只按大小/最早时间执行，不会替你保留特定证据文件。

离线单元测试：

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
.\.venv\Scripts\python.exe -m pytest -q
```

测谎求解相关测试和原始触发证据不随公开仓库分发；验证记录见 [LIE_DETECTOR.md](LIE_DETECTOR.md)。

RL 的可选模型/PPO 测试需要 PyTorch；未安装 torch 时测试模块会自动跳过。RL 动作、键位、奖励、安全层行为和训练命令见 [RL_COMBAT.md](RL_COMBAT.md)。

## 8. 常见问题

| 现象 | 检查 |
|---|---|
| `Startup failed: nameplate template not found` | 运行 `tools\capture_nameplate.py` 生成 `bot\nameplate.png`。 |
| `game window not found` | 确认游戏已启动、未最小化，窗口标题是 `冒险岛怀旧服`。 |
| 捕获尺寸不是 2049×1152 | 把客户端设为 1366×768，Windows 缩放设为 150%；其他尺寸未支持。 |
| 无法启动管理员桥 | 确认以普通用户运行启动脚本、允许 UAC、`.venv` 已安装依赖。 |
| 双击 `StartBot.cmd` 后没有出现面板 | 在终端运行 `StartBot.cmd` 查看引导错误；确认 Python 安装包含 Tkinter，或运行 `scripts\setup.ps1`。 |
| `game window is minimized` / 捕获尺寸显示 0×0 | 还原游戏窗口后再试；最小化的窗口不可捕获。 |
| 面板显示“游戏失焦”且任务没有输入 | 这是设计行为：点击标题栏的“返回游戏”或关闭面板时选择“返回游戏并关闭”。 |
| 关闭面板后任务仍在运行 | 这是设计行为。要在面板内停止，请点“停止挂机”；或游戏内按 F9 / 创建 `bot\STOP`。 |
| 面板 LIE SOLVER 显示“未安装 · 可选” | 没有安装 EasyMaple/PyTorch；自动测谎不可用，按第 6 节安装或在面板中查看环境自检。 |
| 找不到角色/一直不攻击 | 名牌模板要只含名字文字，并与当前 2049×1152 抓屏同尺度；见第 3 节。 |
| 人工补红药后机器人仍标记“红药耗尽” | 新版本在底层会完整休息到 HP/MP 100% 后才重新允许尝试红药；中途补药不会提前结束休息，返回战斗后才会使用。旧任务需重启才会采用新逻辑。 |
| Buff 没有续上 | 在“键位设置”确认该 Buff 的键位、周期和游戏内绑定一致，确认已学会/还有可用次数；调度器不读取图标或冷却，可能因冷却/MP 不足失败。多个 Buff 各自独立周期；旧任务需重启以读取新配置。 |
| 改了键位但机器人没按 | 确认保存了 `bot\keybinds.json`、启动参数带 `--keybinds` 或任务由本版面板启动；看日志是否有 `keybindings applied`。控制器不会修改游戏内绑定，需同步游戏客户端键位；旧任务需重启。 |
| 蓝药没有按预期喝 | 默认蓝药阈值是 0%，只有 MP 读数到 0% 才会按 Insert；如需更早喝，在“阈值设置”里把蓝药阈值调高。该设置对旧任务需重启生效。 |
| 测谎准备弹窗出现但程序仍继续 | 先查 `bot\logs\job_*.log` 是否报模板或焦点错误。未装 EasyMaple 时不会解谜，会安全停机。 |
| 自动回复没有反应 | 先在“聊天设置”确认填了 API Key 且“自动回复附近聊天”开启；查看 `bot\logs\job_*.log` 是否有 `chat settings applied`、`no API key` 或 OCR/API 错误。聊天栏必须是本客户端灰底粉字的普通聊天；旧任务需要重启。 |
| 组队邀请没有自动点确定 | 确认“自动接受组队邀请”开启、Windows 已安装简体中文 OCR 语言包，并查看日志是否有 `party invitation detected`。弹窗文案/按钮若不是“确定/确认/接受/同意/是”等词，OCR 无法匹配；请提供弹窗截图用于校准。已在一个队伍中时不会收到新邀请。 |
| 聊天/组队 OCR 显示缺依赖 | 运行 `.\.venv\Scripts\python.exe -m pip install -r requirements.txt` 或重新执行 `scripts\setup.ps1`；Linux/非 Windows 不在支持范围。 |
| 截图目录越来越大 | 在“阈值设置”调小“截图空间上限”或把“周期截图间隔”设为 0；默认已经仅事件截图。上限在每次保存或启动截图时清理最早图片，至少保留最新一张。 |
| 游戏卡住或被抬到小黑屋 | 立即按 F9 或创建 `bot\STOP`，检查小黑屋/处罚提示，不要依赖自动解除。 |
