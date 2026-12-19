# 组合按键、闪避惩罚与快速动作时序

2026-12-20 加入。目标是让策略自己从奖励里发现“移动 + 跳跃 + 抓绳 / 跳斩 /
移动中拾取”，而不是由脚本替它做闪避决策。

## 新动作（追加在原有 14 个动作之后）

| id | 名称 | 执行内容 |
|---:|---|---|
| 14 | `left_jump` | 按住左，点跳 |
| 15 | `right_jump` | 按住右，点跳 |
| 16 | `jump_up` | 点跳，随后按住上抓绳 |
| 17 | `left_jump_up` | 按住左，点跳，随后按住上抓绳 |
| 18 | `right_jump_up` | 按住右，点跳，随后按住上抓绳 |
| 19 | `left_jump_normal_attack` | 左跳后在空中的第一阶段按普通攻击 |
| 20 | `right_jump_normal_attack` | 右跳空中普通攻击 |
| 21 | `left_jump_strong_attack` | 左跳空中强力攻击 |
| 22 | `right_jump_strong_attack` | 右跳空中强力攻击 |
| 23 | `left_jump_group_attack` | 左跳空中群体攻击 |
| 24 | `right_jump_group_attack` | 右跳空中群体攻击 |
| 25 | `pickup_while_moving` | 保留当前按住的方向键，同时点 Z |
| 26 | `pickup_burst_while_moving` | 保留当前方向键，连续点 Z 六次 |

跳+上动作在点跳后等待 0.06 秒再按住上，并至少保持 0.26 秒，给客户端足够的
抓绳窗口。跳斩在跳后 0.08 秒切到攻击键。`pickup_while_moving` 使用
`preserve_holds`，不会释放之前按住的左/右/上/下方向，因此策略可以在任意移动
状态插入 Z。

动作索引 0–13 保持不变，旧检查点仍可加载；`KeyController` 的状态机继续只在
动作切换时释放不再需要的键。

## 旧检查点的热启动

新动作使动作头从 14 行扩为 27 行，辅助输入从 16 列扩为 29 列。
`load_checkpoint()` 会自动把旧检查点扩展：

- 图像编码器和旧的 14 个动作输出行原样保留；
- 新增动作的行/偏置取对应组件动作的平均（例如 `left_jump_up` 取
  `left`、`jump`、`up` 的平均）；
- 新增动作的 one-hot 辅助列初始为零。

旧的 rollout `npz` 在加载时也会把 `action_names` 中记录的旧 one-hot 向量补零
到新长度；动作 id 不变。已用当前 `balanced_motion_ppo_009.pt` 实测：
`n_actions=27`、`aux_dim=29`，旧的输出在新增 one-hot 为零时与原模型一致。

## Dodge 闪身大师奖励

`MODE_DODGE` 的伤害相关权重大幅提高：

| 项目 | 旧值 | 新值 |
|---|---:|---:|
| `hp_loss` | 1.8 | 4.5 |
| `clean_kill_bonus` | 3.5 | 6.0 |
| `clean_engage_bonus` | 0.007 | 0.015 |
| `death` | 150 | 250 |
| `low_hp_threshold` | — | 55% |
| `low_hp_penalty` | — | 2.0 / 秒（按缺血比例） |

低于 55% HP 时，每步还会按 `(55-HP)/55 * 2.0 * dt` 额外扣分；`balanced` 和
`berserk` 的这两项仍为零。跳斩/跳+上动作现在也会被奖励识别为攻击动作，因此
空挥惩罚、命中交战奖励和干净击杀奖励都适用于新组合。

这只是提高扣血和低血量的惩罚，没有把闪避轨迹写死交给 AI；具体何时移动、
跳跃、抓绳、跳斩和拾取仍由策略探索。

## 更快的运动判断

- `dodge` 模式默认 `action_interval=0.06`、`history_interval=0.05`；
  `balanced`/`berserk` 仍为 0.10/0.10。
- `rl_ppo_cycle.py` 和 `rl_flywheel.py` 都新增 `--action-interval`；
  `--history-interval` 未显式给出时按模式选择上述默认。
- 推理线程数随 `--threads` 传到实时 `--rl-threads`（默认 8），与 PPO 训练线程数一致。
- 实际步频还受截图、HUD OCR、玩家定位和怪物检测耗时限制。若后续要更快，应优先
  优化 RL 循环的观测路径，而不是继续降低按键保持时间。

## 启动 Dodge 飞轮

以当前最好策略热启动，旧的 balanced 状态文件保留：

```powershell
.\.venv\Scripts\python.exe .\scripts\rl_flywheel.py `
  --mode dodge `
  --policy bot\rl_models\models\balanced\balanced_motion_ppo_009.pt `
  --fresh `
  --state-file bot\rl_models\runtime\flywheel_dodge_state.json `
  --log-file bot\logs\rl_flywheel_dodge.log
```

训练数据会写到 `bot\rl_data\datasets\rollouts\dodge\`，新策略写到
`bot\rl_models\models\dodge\dodge_motion_ppo_*.pt`。
