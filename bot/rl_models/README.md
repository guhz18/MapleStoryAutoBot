# MapleStoryAutoBot RL 训练产物

本目录保存 RL 训练相关的模型、报告、配置备份和飞轮状态。  
**模型、报告和配置备份现已纳入 Git**，方便 fork 后直接使用已有的三个奖励模式：

| 模式 | 当前状态里的策略 | 说明 |
|---|---|---|
| balanced（综合） | `models/balanced/balanced_motion_ppo_009.pt` | 最近状态为 `needs_review`，可在面板里选择“重新开始” |
| dodge（闪避） | `models/dodge/dodge_motion_ppo_044.pt` | 已完成 16 个 cycle，当前为手动停止状态 |
| berserk（狂暴） | `models/berserk/berserk_pickup_001.pt` | 当前状态为手动停止，已完成 1 个 cycle |
| BC 初始化 | `models/bc/bc_motion_20261219_1225.pt` | 行为克隆热启动模型 |

各模式目录中还保留了历史 motion PPO 检查点、`.report.json` 和
`.rejected.json`，用于复查训练过程。`reports/` 保存训练报告，
`config-backups/` 保存训练时的 tuning、键位和奖励快照。

## 不提交的内容

以下内容仍然只保存在本机：

- `bot/rl_data/`：expert 数据和 rollout 轨迹（当前约 2 GB）
- `bot/logs/`、`bot/captures/`：运行日志和截图
- `bot/admin_token.txt`、`bot/keybinds.json` 等本机配置
- `runtime/*.tmp*`、临时训练状态文件

## 飞轮状态

`runtime/flywheel_balanced_state.json`、`runtime/flywheel_dodge_state.json`、
`runtime/flywheel_berserk_state.json` 已随仓库提供。其中的项目路径已经改成
相对于仓库根目录的路径，并清除了本机 PID，便于 fork 后继续训练。

从仓库根目录启动控制面板：

```powershell
.\.venv\Scripts\python.exe .\scripts\rl_dashboard.py --bind 127.0.0.1 --port 8765
```

打开 `http://127.0.0.1:8765/` 后，可以在顶部控制面板：

- 查看三个模式的当前策略、cycle 和最近错误
- 选择“续跑现有进度”继续已有飞轮
- 选择“重新开始”并指定一个 `models/<mode>/*.pt` 检查点
- 点击“停止训练”终止当前飞轮及其 live rollout

更多说明见 `docs/RL_COMBOS.md`、`docs/RL_FLYWHEEL.md` 和
`docs/RL_CONTROL_PANEL.md`。
