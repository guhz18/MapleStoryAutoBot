# RL 自动训练飞轮

`scripts/rl_flywheel.py` 把一次性的 `rl_ppo_cycle.py` 包装成持续迭代的
训练控制器：每一轮依次执行

1. 检查管理员桥和运行中的任务；
2. 使用当前 policy 启动 30 分钟 live rollout；
3. 对这份 rollout 做 40 epochs PPO，产出下一份 checkpoint；
4. 把新 checkpoint 作为下一轮 policy，立即开始下一轮。

默认 `--cycles 0` 表示无限循环。状态、历史指标和失败原因在
`bot/rl_models/runtime/flywheel_<mode>_state.json`，完整过程日志在
`bot/logs/rl_flywheel_*.log`。调试面板读取最新的 flywheel state 并显示
当前 cycle、上一轮指标和恢复事件。

## 启动

```powershell
.\.venv\Scripts\python.exe .\scripts\rl_flywheel.py `
  --policy bot\rl_models\models\balanced\balanced_motion_ppo_003.pt `
  --state-file bot\rl_models\runtime\flywheel_balanced_state.json `
  --fresh --mode balanced --seconds 1800 --history-interval 0.1
```

首次启动用 `--fresh --policy ...`。之后恢复中断的飞轮时去掉 `--fresh`，
只指定同一个 `--state-file`；脚本会从该 state 里的 `current_policy`
继续。再次传入 `--policy` 可手动把 chain 切回某个 checkpoint。

- `--cycles N`：本次进程只完成 N 个成功 cycle 后停下，方便人工验证；默认 0
  不限。
- `--max-consecutive-failures`：连续失败达到该值后把状态设为
  `needs_review` 并退出，避免在管理员桥断开、账号安全事件或游戏窗口消失时
  无限重试。
- `--retry-delay`：失败后先恢复角色位置，再等待指定秒数重试。

## 失败恢复

每一轮 live 失败时，飞轮会：

- 如果该轮已有 `summary_*.json` 但没有新 checkpoint，先在**同一份**
  rollout 上重试 PPO，避免丢掉已采集数据；
- 如果没有可训练数据，通过管理员桥启动
  `bot/run_bot.py --recover-only`，先恢复角色位置，再重试 live；
- 连续失败次数达到上限后停下并标记 `needs_review`。

**质量门禁**：新 checkpoint 只有同时通过以下检查才会成为下一轮 policy：
PPO `value_loss` 不高于 50、`mean_reward` 不低于 -0.75、无击杀惩罚总量
不高于 800、transitions 不少于 500、进度事件不少于 3、日志中 `floor
switch failed` 不多于 1 次。被拒绝的 checkpoint 保留原文件并写入
`*.rejected.json`，飞轮回到旧 policy 重试。这防止“角色卡在绳子上 13 分钟、
无击杀惩罚爆炸到 1415、PPO value_loss 390”这类受污染循环继续污染模型。

`run_bot` 的恢复路径负责处理地图死角：

- 右侧管道口袋（`ground_right`）先使用 apex-jump 离开，避免再落入更深
  的 x≈109 死角；
- ground 恢复尝试耗尽后，按 `Esc` → `Enter` 打开切换频道窗口，方向键
  选中相邻频道并 `Enter` 确认，角色会重生在本地图顶部的出生点，再执行
  原有顶层下跳恢复；
- 顶层下跳失败和离开支持楼层也走同一个频道重生兜底；
- 启动和主循环都有这条兜底，并且新增 `--recover-only`，只做定位恢复
  后退出，供飞轮调用。
- 楼层切换连续失败 2 次会立即触发频道重生；角色静止且 120 秒没有 EXP
  进度（例如卡在绳子上，最小地图仍把它显示在第三层）也会触发。这样既
  消除“看起来在层上、实际下不来”的死角，也避免无击杀二次惩罚无限累积。

注意：切换频道会短暂重新加载地图；过程中触发的测谎仍由原有自动求解器
处理。无法通过的测谎、账号警告或人工 STOP/F9 不会继续自动循环，而是写入
`needs_review`/`stopped_manually` 供人工确认。

## 当前状态（2026-12-19 18:35 停轮审查）

- 启动时间：2026-12-19 18:01（Asia/Shanghai）
- 起始 policy：`balanced_motion_ppo_003.pt`
- 第 1 轮：角色因 R2 绳/楼层切换失败静止约 13 分钟，无击杀惩罚累计
  1415，PPO `value_loss=390.78`；`balanced_motion_ppo_004.pt` 已判定
  拒绝并写入拒绝标记，状态回滚到 `balanced_motion_ppo_003.pt`。
- 第 2 轮刚启动就检测到测谎，自动求解器失败（`outcome=failed`），角色进入
  Truth Booth；倒计时结束后游戏弹出第二次账号警告：
  “使用测谎仪后 发现你使用过非法程序。再次被发现你会被封闭账号。”
  角色被送到废弃都市。飞轮按安全规则停止在 `needs_review`，未再自动启动。
- 状态文件：
  `bot/rl_models/runtime/flywheel_balanced_state.json`
- 日志：
  `bot/logs/rl_flywheel_20261219_180113.log`
- 面板：<http://127.0.0.1:8765/>

账号安全事件优先于“飞轮不停”：测谎失败、账号警告、连续失败和人工 STOP
会写入 `needs_review`/`stopped_manually`，需要人工恢复角色和重新确认后再
从 state 继续。普通定位死角、楼层切换失败、PPO 单次失败和受污染 checkpoint
则由飞轮自动恢复/拒绝重试。
