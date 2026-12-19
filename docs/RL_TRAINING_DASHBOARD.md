# RL reward、运动历史输入与训练调试面板

本文对应 2026-12-19 新增的内容；它不改变 legacy 控制器的默认行为。所有
RL 数据/模型仍在项目的 `bot/rl_data`、`bot/rl_models` 下，未使用 E: 盘。

## 1. 当前 reward 函数

代码位置：`bot/rl/rewards.py`。下面是 14 个项的完整系数。它们都是 **reward
系数**，不是神经网络的逐层参数；不同 mode 的策略用不同系数训练。

| 项 | 含义 | balanced | dodge | berserk |
|---|---|---:|---:|---:|
| `hp_loss` | 每个 HP 百分比点损失（HUD 单位） | 0.8 | 1.8 | 0.10 |
| `exp_gain` | 每个 EXP 百分点进度 | 2.5 | 2.0 | 3.5 |
| `time` | 每经过 1 秒 | 0.05 | 0.04 | 0.12 |
| `level_up` | 升级单次奖励 | 30 | 25 | 40 |
| `death` | HP 归零单次惩罚 | 100 | 150 | 60 |
| `no_kill_grace` | 无 EXP 进度的宽限秒数 | 7 | 7 | 6 |
| `no_kill_rate` | 宽限期后每秒线性惩罚率 | 0.0015 | 0.00175 | 0.002 |
| `no_kill_accel` | 宽限期后每秒二次惩罚系数 | 0.00005 | 0.00006 | 0.00006 |
| `engage_bonus` | 攻击动作且有目标在射程内，每步 | 0.002 | 0.002 | 0.002 |
| `clean_engage_bonus` | 上述交战步未掉血的额外奖励 | 0.005 | 0.007 | 0.0 |
| `clean_kill_bonus` | 从上次进度以来未掉血、再次取得进度 | 2.5 | 3.5 | 1.0 |
| `move_cost` | 按小地图玩家点移动距离 | 0.008 | 0.006 | 0.010 |
| `pickup_bonus` | 每次成功拾取 | 0.25 | 0.25 | 0.20 |
| `occlusion_pickup_bonus` | 玩家被遮挡时发出拾取动作，每步 | 0.15 | 0.15 | 0.10 |

每个决策步：

```
base_reward = exp_gain * w_exp
            - hp_loss * w_hp
            - dt * w_time
            + level_up? w_level : 0
            - death? w_death : 0

no_kill_penalty = 0
if 没有 EXP 进度:
    overdue = max(0, 秒数 - w_grace)
    no_kill_penalty = (w_rate * overdue + w_accel * overdue^2) * dt

reward = base_reward
       - no_kill_penalty
       + clean_kill_bonus
       + engage_bonus
       - move_cost * moved_distance
       + pickup_bonus * pickups
       + occlusion_pickup_bonus
```

几个容易误读的实现细节：

- `clean_kill_bonus` 和统计里的 `clean_kills` 实际按 **EXP 进度事件**
  计算；MAP 目前没有独立、可靠的“怪物死亡”识别。它表示自上次进度以来
  没有掉血且这一步又获得了进度，不是对真实击杀数的独立验证。
- 无进度惩罚使用 wall time；每次 EXP 进度会把计时清零。
- “无伤”指本步 `hp_loss <= 0`；从上次进度以来累计掉血由另一个标记维护。
- 目标在射程内由主循环的 targets-in-range 提供；动作名以 `normal_attack_`、
  `strong_attack_`、`group_attack_` 开头才算攻击。
- 拾取奖励只统计成功拾取数量；`occlusion_pickup_bonus` 还会在玩家遮挡时
  给拾取动作一步奖励，用来给遮挡下的拾取探索提供梯度信号。

## 2. 角色附近的输入裁剪

代码位置：`bot/rl/observation.py`。

单帧模型的图像输入：

- 原生裁剪：`640 × 480` 像素，以识别到的玩家位置为中心。
- 裁剪中心：`x = player_x`，`y = player_y + player_y_offset`；
  当前 `player_y_offset = 70` 像素（名字牌/角色识别点向下的补偿）。
  假设识别点在裁剪坐标系内，裁剪窗口水平为 player ±320 像素，垂直大致为
  player −170 到 player +310 像素。
- 下采样：`96 × 72`，RGB，即每帧 `96×72×3`。
- 画面边缘之外用黑色填充，玩家仍然在中心。
- 此外模型还接收 16 维 aux：`hp/100`、`mp/100`、上一动作的 14 维
  one-hot。这个 aux 只有上一动作，没有视觉历史；视觉历史是本次新增的
  motion 档位提供的。

最近 RL 运行的实测决策节奏约为 0.42–0.51 秒/步（约 2–2.4 Hz），
例如 3,545 transitions / 1,798.74 s = 0.507 s，3,815 / 1,798.2 s = 0.471 s，
3,902 / 1,646 s = 0.422 s（berserk 提前停止的那次）。
`action_interval=0.10` 是动作执行后的最小按住时间，不是完整的“观测到下一
次观测”的实际间隔；实际间隔还包括观测/OCR/动作执行。这个区别在 dashboard
中被明确显示，不会把 0.10 s 当成实测帧间隔。

## 3. 模型档位与对象/运动历史

档位名：

- `single`（单帧，低阶）：保留原输入 `96×72×3`；原有所有单帧 BC/PPO
  模型和 checkpoint 无需改动。
- `motion`（运动历史，高阶）：输入堆叠 `T` 张过去的 `96×72×3` 帧，沿通道
  拼成 `96×72×(3T)`；当前支持 `T≥2`。帧的顺序是从旧到新；缺失的早期帧
  用最早可用帧左填充。没有使用未来帧，也没有让模型输出历史偏移或出手
  时机。

实现位置：`bot/rl/history.py`、`bot/rl/model.py`、`bot/rl/bc.py`、
`bot/rl/runtime.py`。checkpoint 记录 `history_frames`、`input_channels` 和
`tier`；加载旧 checkpoint 时从第一层卷积推断单帧，不需要重训旧模型。

- 单帧模型参数约 67,599；2 帧 motion 模型约 68,031。
- `rl_bc.py --history-frames 2` 可以从已有单帧 expert 数据重建前序帧并创建
  motion 档位；若给的是单帧模型，可用 `--history-frames 2` 把第一层卷积
  升级（历史通道初始为 0）后继续 BC。
- BC 的 motion 档位可以从单帧 expert 记录重建每个 episode 内的前序帧；
  episode 的 `dones=True` 会清空历史，不跨 episode。
- PPO 是 on-policy：motion checkpoint 需要由 motion 策略实际记录的 rollout；
  `rl_train.py` 会拒绝单帧数据和 motion checkpoint 的混用，因为旧
  log-prob/value 是在另一组输入上产生的。runtime 记录的 motion 数据已经把
  堆叠后的输入写入 episode 的 `images`，所以新的 rollout 可以直接用于 PPO。
- 当前 history 的定义是“相邻策略决策帧”；因此两个历史帧的实际间隔等于
  策略观测间隔（当前约 0.5 s），不是 0.1 s。若需要严格的 0.1 s 两帧，需要
  在真实游戏画面上做独立的高速帧采样，并与数据采集/BC 数据格式同步；当前
  版本没有伪装成已经做了 0.1 s。dashboard 会显示实测值，并保留这个说明。

本轮还实际训练了一个 2 帧 motion 档位的 BC 版本，用来验证输入/训练/面板
链路：`bot/rl_models/models/bc/bc_motion_20261219_1225.pt`，10,409 个
examples，80 epochs，最佳验证准确率 0.8300；旧单帧全模型为 0.8377。它只是
输入档位的 BC 验证，不是游戏内性能提升，也尚未用于新一轮 live rollout；
当前角色仍被卡在图底部，motion PPO 需要先恢复实机并重新采集 motion 轨迹。

## 4. 训练调试面板

启动：

```powershell
python scripts/rl_dashboard.py --open
```

默认地址 `http://127.0.0.1:8765/`，只绑定 `127.0.0.1`，没有外部认证，
是 trainer-only 的调试工具，不是给普通用户的界面。也可以直接看一次 JSON：

```powershell
python scripts/rl_dashboard.py --snapshot
```

面板每秒读取：

- `bot/rl_models/runtime/training_status.json`：BC/PPO 训练。
- `bot/rl_models/runtime/rollout_status.json`：可选 live rollout。
- `bot/rl_models/runtime/frames/*.png`：最近一次输入/历史帧样本。

训练脚本默认写入 training status；要关闭可加 `--no-status`。live rollout
需要显式开启：

```powershell
python bot/run_bot.py ... --rl-policy <policy.pt> \
  --rl-debug-dir bot/rl_models/runtime
```

面板内容：

- 当前阶段（BC warm-start、PPO update、live rollout）、运行/完成/过期状态、
  epoch 进度条和训练运行信息；
- 输入裁剪尺寸、单帧 tensor、堆叠通道、输入档位、配置动作保持时间、
  实测历史帧间隔；
- 当前输入样本（history/current）以及标签；
- 三种 mode 的完整 reward 系数表和公式；当前 mode 高亮；
- BC 的 val/train accuracy 与 loss，或 PPO 的 policy/value/entropy 实时折线；
- live rollout 的 transitions、episodes、rewards、HP loss、progress events、
  pickups/attempts、遮挡拾取等统计与最近 reward breakdown。

本轮没有改动普通 legacy 启动路径；训练状态写入是 opt-in/调试性质，live
写入只在显式传入 `--rl-debug-dir` 时发生。
