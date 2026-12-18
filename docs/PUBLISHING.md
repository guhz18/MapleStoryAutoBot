# GitHub 发布前检查清单

当前工作区里的 `MapleStoryAutoBot/` 已经是一个 Git 仓库，`origin` 已指向 <https://github.com/guhz18/MapleStoryAutoBot> 并已推送 `main`。本清单保留下来，供后续更新、发布检查和重新创建仓库时使用。

## 1. 先做许可证决定

本项目目前**没有** `LICENSE`，因此默认保留所有权利。公开前请选择并添加适合你用途的许可证（例如 MIT、Apache-2.0，或保留专有/私有仓库）。如果你的计划是只公开二进制、不公开源码，也需要相应调整本目录的发布方式。

EasyMaple 没有被包含；不要在未确认其许可的情况下把 `third_party/easymaple/` 加入 git。

## 2. 发布内容审查

1. 确认 `bot/nameplate.png`、`bot/admin_token.txt`、`bot/live_*`、`bot/tuning.json` / `.tmp`、`bot/keybinds.json` / `.tmp`、`bot/chat_settings.json` / `.tmp`、`bot/logs/`、`bot/captures/`、`bot/rl_data/`、`bot/rl_models/` 均不在待提交文件里（`.gitignore` 和发布构建均已列出）；`chat_settings.json` 含明文 DeepSeek API Key，也绝不能进入发布包或日志。
2. 确认没有 `third_party/easymaple/` 或模型权重被提交；当前小规模 RL 训练数据/模型放在仓库内被忽略的 `bot/rl_data`、`bot/rl_models`，GB 级数据集才建议移到仓库外的大容量盘。
3. 确认没有本地测试视频、你自己的账号名、服务器地址或私有账号/支付配置。
4. 检查是否保留游戏界面模板 `bot/lie_detector.png`、`bot/lie_success_dialog.png`；若你的发布政策或当地法律不允许，应删除并让使用者自行截取替换。
5. `bot/lie_handler.py` 默认启用测谎检测/自动求解；若要公开发布，请在 README/仓库简介中明确它依赖未分发的 EasyMaple，并保留风险声明。
6. 确认 `assets/app.ico` 是本项目自绘图标，`docs/assets/dashboard-preview.png` 由 `tools/dashboard.py --demo` 合成数据生成，未包含真实角色名、日志、UAC token 或游戏录屏。

## 3. 运行检查

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe .\scripts\build_release.py
```

构建产物默认在 `dist\`，其中应不包含虚拟环境、个人模板、本地调参文件、聊天 API Key 设置、运行时日志或 EasyMaple。可以再用 `scripts\build_release.py --output <路径>` 生成到别处。

## 4. 创建仓库并推送

先在 GitHub 创建仓库（建议先设为私有检查，再公开），然后在本目录执行：

```powershell
git init -b main
git add .
git commit -m "Initial public preview"
git remote add origin https://github.com/<owner>/<repo>.git
git push -u origin main
```

若系统尚未配置 git 身份，需要先设置 `user.name` 和 `user.email`。检查 `git status`，确保没有运行时文件被加入版本库。

## 5. 发布 Release 与仓库描述

- 把 `dist\MapleStoryAutoBot-v0.1.0.zip` 及 `.sha256` 上传为 GitHub Release 附件；
- 仓库描述建议写明“Windows-only research prototype; not affiliated with the game; automation may violate Terms of Service; EasyMaple not included”；
- 不要在 README 或仓库简介中承诺“防封”“免检测”或保证通过验证；
- 发布前再读一遍 [BOUNDARIES.md](BOUNDARIES.md) 和 [THIRD_PARTY_NOTICES.md](../THIRD_PARTY_NOTICES.md)。

本发布包不含签名 EXE、自动更新程序或远程服务。若后续需要一键安装器/EXE，可以先在私有仓库开发，并为 EasyMaple 与游戏 UI 资产单独处理许可。
