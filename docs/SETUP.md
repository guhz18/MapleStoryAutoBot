# 安装与运行

本版是 Windows 源码发行版，经过验证的环境见 [BOUNDARIES.md](BOUNDARIES.md)。不按本文准备环境时，程序会因窗口标题、捕获尺寸、HUD 坐标、键位或模板不匹配而无法正常工作。

## 1. 安装 Python 与依赖

需要 Windows 10/11 x64 和 Python 3.10–3.12（64 位；验证环境为 3.10.5）。建议使用官方安装器并勾选 `Add python.exe to PATH`。然后在仓库根目录运行：

```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\setup.ps1
```

脚本会在仓库根目录创建 `.venv` 并安装 `requirements.txt`。没有 `-WithLieSolver` 开关时不会下载 PyTorch。

需要测谎仪自动跟随求解器时，可先安装 PyTorch CPU 版：

```powershell
.\.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cpu
```

或使用 `setup.ps1 -WithLieSolver`。EasyMaple 源码/权重**不会自动下载**，原因见 [LIE_DETECTOR.md](LIE_DETECTOR.md)。

## 2. 准备游戏环境

本版只针对以下配置做过实测：

- 游戏客户端以管理员身份运行；窗口标题为 `冒险岛怀旧服`，窗口类为 `UnityWndClass`。
- 客户端逻辑分辨率 1366×768，Windows 显示缩放 150%，抓屏尺寸因此为 **2049×1152**。HUD、地图和模板坐标都按此尺寸校准。
- 地图为 `金银岛 / 堕落主义`，角色为已验证的 32 级战士和对应技能。其他地图、职业、分辨率或 UI 版本未支持。
- 游戏界面语言为当前中文版本；不匹配时模板识别会失败。通用测谎模板已附带，但仍需先在自己的客户端上确认匹配。
- 进入地图后，角色要有名字牌，小地图可见，角色周围没有遮挡 UI 的大窗口或弹窗。不要最小化游戏。
- 游戏内键位必须与下表一致（本项目不会重新绑定按键）：

| 动作 | 键位 |
|---|---|
| 向左/右移动 | ← / → |
| 跳跃 | Alt |
| 普通攻击 | Ctrl |
| 强力攻击 X | X |
| 群体攻击 C | C |
| 拾取 | Z |
| 红药 | Delete |
| 蓝药 | Insert |
| 坐下/站起 | `=` |
| 手动停止自动挂机 | F9 |

注：F9 是控制器自身的停止键，通过全局按键状态读取。X/C 以游戏内允许的攻速连发，依赖“按住”行为；键位或技能消耗与验证版不同会导致策略失误。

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

### 双击启动（推荐）

在仓库根目录双击 `StartBot.cmd`。它会：

1. `.venv` 不存在时运行 `scripts\setup.ps1` 安装核心依赖；
2. 名牌模板不存在时运行截取工具（需要先打开游戏并保持角色可见）；
3. 运行环境检查，未通过时停在该窗口并保留报错；
4. 请求 UAC 启动/复用管理员桥，检查是否已有挂机任务在运行，然后提交 `bot/run_bot.py`。

只检查环境、不请求 UAC 也不启动任务：

```powershell
.\StartBot.cmd -CheckOnly
```

### 命令行启动（分步/自定义参数）

```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\start.ps1
```

启动脚本会：

1. 检查 `.venv`、名牌模板和 `lie_detector.png`、`lie_success_dialog.png`；
2. 通过 `bot\admin_launch.ps1` 请求 UAC 启动管理员桥（首次会生成随机 `bot\admin_token.txt`）；
3. 用本仓库的 `.venv\Scripts\python.exe` 在管理员桥中启动 `bot/run_bot.py`，并在终端打印任务 JSON（含日志路径）。

程序刚开始时可能需要把游戏切回前台。焦点被其他窗口占用时，控制器会释放攻击键、暂停输入并尝试恢复游戏前台。

停止方式（任选）：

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
- `bot\captures\`：启动、定期、失败和测谎证据截图/帧。

这些文件包含角色名、聊天内容和游戏画面，已在 `.gitignore` 中排除。不要公开上传。

离线单元测试：

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
.\.venv\Scripts\python.exe -m pytest -q
```

测谎求解相关测试和原始触发证据不随公开仓库分发；验证记录见 [LIE_DETECTOR.md](LIE_DETECTOR.md)。

## 8. 常见问题

| 现象 | 检查 |
|---|---|
| `Startup failed: nameplate template not found` | 运行 `tools\capture_nameplate.py` 生成 `bot\nameplate.png`。 |
| `game window not found` | 确认游戏已启动、未最小化，窗口标题是 `冒险岛怀旧服`。 |
| 捕获尺寸不是 2049×1152 | 把客户端设为 1366×768，Windows 缩放设为 150%；其他尺寸未支持。 |
| 无法启动管理员桥 | 确认以普通用户运行启动脚本、允许 UAC、`.venv` 已安装依赖。 |
| 找不到角色/一直不攻击 | 名牌模板要只含名字文字，并与当前 2049×1152 抓屏同尺度；见第 3 节。 |
| 测谎准备弹窗出现但程序仍继续 | 先查 `bot\logs\job_*.log` 是否报模板或焦点错误。未装 EasyMaple 时不会解谜，会安全停机。 |
| 游戏卡住或被抬到小黑屋 | 立即按 F9 或创建 `bot\STOP`，检查小黑屋/处罚提示，不要依赖自动解除。 |
