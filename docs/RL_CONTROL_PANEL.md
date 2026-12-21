# RL 飞轮控制面板

`scripts/rl_dashboard.py` 现在不只是只读观察面板，还集成了训练飞轮控制。
页面地址默认是 `http://127.0.0.1:8765/`。

![RL 飞轮控制面板](assets/rl-control-panel.png)

## 能做什么

控制面板在页面顶部，包含：

- 三个模式卡片：`balanced`（综合）、`dodge`（闪避）、`berserk`（狂暴）。
  每个卡片显示模式状态、当前 cycle、完成 cycle、当前策略和最近错误。
- **继续训练**：复用该模式已有的 `flywheel_<mode>_state.json`，不覆盖
  cycle 历史，也不重置当前策略。
- **重新开始**：要求选择策略检查点，使用 `--fresh` 新建训练历史。
- **成功 cycle 上限**：默认 `0`，表示一直运行，直到手动停止。
- **停止训练**：终止当前飞轮、PPO 子进程以及当前 live rollout。

面板一次只允许一个飞轮运行。其他模式可以保留自己的状态文件，切换模式时
先停止当前飞轮即可。

## 启动面板

```powershell
cd 'D:\GHz_Spark\MapleStoryAuto\MapleStoryAutoBot'
.\.venv\Scripts\python.exe .\scripts\rl_dashboard.py --bind 127.0.0.1 --port 8765
```

浏览器打开 `http://127.0.0.1:8765/`。需要只读面板时加 `--no-control`。
面板的模型检查点列表默认扫描 `bot\rl_models\models\**\*.pt`，可用
`--models-dir` 覆盖；训练日志默认写入 `bot\logs\`，可用 `--logs-dir` 覆盖。

## 面板背后的接口

- `GET /api/status`：训练、rollout、所有 flywheel 状态和策略目录。
- `POST /api/flywheel/start`：
  ```json
  {"mode": "dodge", "fresh": false, "cycles": 0}
  ```
  全新训练时再加 `"policy": "bot/rl_models/models/dodge/..."`。
- `POST /api/flywheel/stop`：停止所有训练飞轮和相关子进程。

控制 POST 请求必须带自定义请求头 `X-Dashboard-Control: 1`；普通网页无法
跨站带上这个头，因此不需要额外账号系统。控制逻辑在
`bot/rl_control.py`，面板进程本身不直接操作游戏客户端。

## 停止时发生什么

1. 写入 `bot/STOP` 作为飞轮/实时 live 的紧急停止信号。
2. 终止 `rl_flywheel.py`、`rl_ppo_cycle.py` 及带 `--rl-policy` 的实时
   `run_bot.py` 训练进程。
3. 通过本地 admin bridge 终止名为 `rl_ppo_*` / `rl_recover` 的运行中任务。
4. 把仍处于活跃状态的状态文件标记为 `stopped_manually`，保留 cycle 历史、
   policy 和日志。
5. 所有相关进程退出后移除 `bot/STOP`；如果还有进程没有退出，保留停止文件
   并在面板中报告，避免下次训练被悄悄干扰。

## 安全边界

- 默认只绑定 `127.0.0.1`；不要把这个面板直接暴露到公网。
- 策略检查点只能来自 `bot/rl_models/models` 目录。
- 面板启动的是仓库现有 `rl_flywheel.py`；它不修改游戏客户端，也不绕过现有
  测谎/账号安全停止逻辑。
- 飞轮的质量失败和普通实时失败会自动回滚并继续；真正的账户安全事件、
  `F9` 和 `bot/STOP` 仍按既有策略停止。

## 已发布的训练产物

balanced、dodge、berserk 三个模式的模型检查点、报告、训练配置快照和
当前飞轮状态已纳入 Git；状态文件内的路径已改成仓库相对路径。原始
rollout 数据集仍在 `bot/rl_data/` 中，体积较大，不随源码仓库发布。
具体当前版本见 `bot/rl_models/README.md`。

## 相关代码

- `bot/rl_control.py`：启动、停止、进程检查、状态汇总。
- `scripts/rl_dashboard.py`：HTTP 接口和状态快照。
- `bot/rl/dashboard.html`：新的中文控制台界面。
- `tests/test_rl_control.py`：控制器和 POST 请求头保护的测试。
