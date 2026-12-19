# RL reward、运动历史输入与训练调试面板

本文对应 2026-12-19 新增的内容；它不改变 legacy 控制器的默认行为。所有
RL 数据/模型仍在项目的 `bot/rl_data`、`bot/rl_models` 下，未使用 E: 盘。

## 1. 当前 reward 函数

代码位置：`bot/rl/rewards.py`。下面是 15 个项的完整系数。它们都是 **reward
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
| `whiff_penalty` | 攻击动作但射程内没有目标 | 0.35 | 0.50 | 0.20 |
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
       - whiff_penalty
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
- `whiff_penalty` 在攻击动作且最新画面中射程内目标数为 0 时扣除。当前还不能
  可靠读取每次砍击的真实伤害数字，所以它是“没有目标却挥刀”的空击信号，不是
  逐刀伤害确认；有当前目标时才给 `engage_bonus`，并关闭本项。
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

旧单帧/决策帧运行的实测策略观测节奏约为 0.42–0.51 秒/步（约 2–2.4 Hz），
例如 3,545 transitions / 1,798.74 s = 0.507 s，3,815 / 1,798.2 s = 0.471 s，
3,902 / 1,646 s = 0.422 s（berserk 提前停止的那次）。
`action_interval=0.10` 是动作执行后的最小按住时间，不是完整的“观测到下一
次观测”的实际间隔。

Motion 档位现在支持 `RlConfig.history_interval` 定时高速采样，默认
**0.10 秒**；每次动作前在实时画面上连续抓取 T 帧，并对每帧重新定位玩家
再裁剪。60 秒实测历史帧间隔约 **0.107–0.111 秒**。`--rl-history-interval 0`
仍可选择旧的相邻决策帧历史。因为历史上限定了 `T≥2`，两帧 motion 档位就是
当前帧 + 0.1 秒前的历史帧。这个间隔在数据与 dashboard 中会显示为目标值和
实测值，二者不混同。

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
- 单帧模型升级到 motion 档位时，旧 RGB 卷积权重放入“当前帧”通道，新增历史
  通道以 0 初始化，因此初始行为等价于旧模型。`balanced_motion_seed_20261219_v2.pt`
  就是以 `balanced_pickup_002.pt` 这样升级得到的 PPO 初始化种子。
- PPO 是 on-policy：motion checkpoint 需要由 motion 策略实际记录的 rollout；
  `rl_train.py` 会拒绝单帧数据和 motion checkpoint 的混用，因为旧
  log-prob/value 是在另一组输入上产生的。runtime 记录的 motion 数据已经把
  堆叠后的输入写入 episode 的 `images`，所以新的 rollout 可以直接用于 PPO。
- 实机高速采样时，每帧都会用最新画面重新寻找玩家位置，再把同一最新画面
  用于射程判断和自动朝向；这样避免额外抓帧的时间差造成“看见怪物却按旧画面
  空挥”的假空击。奖励仍使用最新的 targets-in-range。

本轮还实际训练了一个 2 帧 motion 档位的 BC 版本，用来验证输入/训练/面板
链路：`bot/rl_models/models/bc/bc_motion_20261219_1225.pt`，10,409 个
examples，80 epochs，最佳验证准确率 0.8300；旧单帧全模型为 0.8377。该 BC
使用相邻决策帧历史，是运动输入链路的验证模型；新的高速 Motion PPO 使用
`balanced_motion_seed_20261219_v2.pt`（从 balanced_002 升级的零历史通道种子）
进行 0.1 秒高速采样。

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

## 5. 自助启动一组 PPO（采集 + 更新）

推荐用 `scripts/rl_ppo_cycle.py`；它会：

1. 通过现有管理员桥启动 `bot/run_bot.py` 采集 RL rollout；
2. 等采集结束后，运行 `scripts/rl_train.py` 做 PPO 更新；
3. 实时写入 dashboard 状态，并输出下一 checkpoint。

运行前确保：

- 管理员桥在运行（`python bot\admin_client.py ping` 返回 ok）；
- 小地图处于**展开且完整**的布局（标题栏下面有地点信息和地图；如果只剩
  “金银岛 …”标题或地图被折叠，点小地图标题栏的 `+` 直到完整地图出现）；
- 当前没有另一个运行中的 bot（脚本也会检查并拒绝）。

示例（PowerShell，在仓库根目录执行）：

```powershell
.\.venv\Scripts\python.exe .\scripts\rl_ppo_cycle.py `
  --policy bot\rl_models\models\balanced\balanced_motion_seed_20261219_v2.pt `
  --mode balanced --seconds 1800 --history-interval 0.1 `
  --record-dir bot\rl_data\datasets\rollouts\balanced\20261219_1330_motion_ppo `
  --output bot\rl_models\models\balanced\balanced_motion_ppo_001.pt `
  --epochs 40 --batch-size 64 --lr 0.0001 --entropy-coef 0.015 --threads 8
```

- `--seconds` 是 live rollout 时长；实际采样条数受动作/观测速度影响。
- `--history-interval 0.1` 是 motion 历史帧目标间隔；必须用 2 帧或更多
  历史通道的 checkpoint 才能获得运动历史。
- 只训练已有 rollout、不采集：给 `--dataset <rollout目录>`（仍会用
  `--policy` 作为 PPO 初始化模型）。
- 只采集不训练：加 `--skip-train`。
- 采集中断但想用已经写入的数据训练：加 `--train-partial`。
- 想换 mode/时长/输出路径，改对应参数即可。也可以在控制面板/管理员桥
  启动 `bot/run_bot.py`，等它结束后再单独运行 `scripts/rl_train.py`；
  orchestrator 只是把这两步串起来。

当前实机若显示 “MP potions look exhausted”，bot 会按安全层回退到普通攻击
（Ctrl）；如需继续使用 X/C 技能，重新补充蓝药后再启动一组。

## 6. 2026-12-19 第一组 Motion balanced PPO 结果

使用 `balanced_motion_seed_20261219_v2.pt`、0.10 秒高速历史、30 分钟
live rollout，采集结束后自动跑了 40 epochs PPO。产物：

- rollout：`bot/rl_data/datasets/rollouts/balanced/20261219_1312_motion_ppo`
- 模型：`bot/rl_models/models/balanced/balanced_motion_ppo_001.pt`
- PPO report：`policy_loss=-0.00872`、`value_loss=5.653`、`entropy=0.847`，
  2,033 transitions。

这组的统计与问题：

- 2,033 transitions / 64 episodes / 42 pickups / 8 个 tracker 进度事件 /
  30 HP 损失；机器人实际 HUD EXP 从约 31.33% 到 37.90%，约 6.6 个百分点的
  真实提升。tracker 报告 `exp_gain_total=35.74`，这是错误的——一次
  game foreground lost + minimap-dot 瞬时失败期间 EXP 被读成 1.61%，下一帧
  恢复为 33.33%，产生了 31.72 点的假进度和一条 `reward=78.96` 的离群
  transition。
- 攻击共 1,234 个 engage steps，其中 342 个空击步，空击惩罚累计 119.7；
  说明新的空击信号确实在起作用，但这组 policy 还远未做到“每刀命中”。
- HP/MP 药水在约 13:34 耗尽；之后 bot 按安全层去底层休息，最后约 6 分钟
  没有 RL transitions。日志没有新的测谎/警告事件；但 13:20 附近出现多次
  游戏窗口焦点丢失和 minimap dot 瞬时丢失。

因此这组 PPO checkpoint 只作为**带污染的首轮候选**，不作为最终验收；PPO
value loss 偏高与上述离群奖励一致。已经加入 `MAX_PLAUSIBLE_EXP_GAIN=15`
防护：非升级情况下单步 EXP 跳变超过 15 点按 HUD 噪声忽略，避免再次把恢复
读数当进度。下一组需要在补充 HP/MP 药水、把角色放回可战斗层后重新采集；
建议同时确认窗口焦点稳定、小地图保持展开。

## 7. 2026-12-19 两组干净 Motion 训练结果（进行中）

补满红药/蓝药后，重启了不继承上一组污染权重的干净训练链。两组都使用
0.10 秒历史、`balanced` 模式、同一份空击惩罚与新 EXP 防护。

| 组 | 起始策略 | transitions | 进度事件 | 实际/记录 EXP | HP 损失 | 空击/攻击 | pickups | PPO 结果 |
|---|---|---:|---:|---:|---:|---:|---:|---|
| 干净 seed | `balanced_motion_seed_20261219_v2` | 1656 | 9 | 约 +6.3（记录 +5.62） | 70 | 143 / 1180（12.1%） | 212 | `balanced_motion_ppo_002.pt`：value loss 1.67、policy loss -0.041 |
| 评估 PPO 002 | `balanced_motion_ppo_002` | 2041 | 10 | 约 +7.6（记录 +6.02） | 104 | 134 / 1440（9.3%） | 314 | `balanced_motion_ppo_003.pt`：value loss 5.12、policy loss -0.027 |

审查结论：

- PPO 002 把空击率从 12.1% 降到 9.3%，但有意义的进度/EXP 并没有提升，
  HP 损失反而上升；还没有达到可接受水平。第三组 PPO（`ppo_003`）尚未评估，
  不能把 `ppo_002/003` 当作最终模型。
- 第二组曾因药水确认延迟被误判“HP 药水耗尽”并提前去底层休息（当时红药实际
  仍有 2144 瓶）。`drink_hp`/`drink_mp` 已增加约 1 秒的延迟确认窗口，第二组
  全程 30 分钟没有再误判。
- 第二组仍出现一次测谎并自动通过；日志没有新的警告。
- 第二组结束时角色又落在右下管道口袋（ground_right，dot≈(109, 201.5)）。
  这不是可战斗层，需要恢复到第三层后继续下一轮。现有 `recover_from_ground`
  在 x≈147 的同一口袋会失败；已加入“先原地起跳、上升后再左移”的 apex-jump
  恢复分支，并把使用阈值限制在 x>120，避免再次越过 x≈109 的更深死角。
- 面板的实时采集卡已增加空击率显示（`whiff_steps / (engage_steps + whiff_steps)`）。

## 8. 自动飞轮与任意状态恢复

`scripts/rl_flywheel.py` 已将单轮 `live → PPO` 训练变成持续循环；状态和
失败恢复规则见 [RL_FLYWHEEL.md](RL_FLYWHEEL.md)。面板新增 Flywheel 卡片，
显示当前 cycle、上一轮指标、失败次数、恢复事件和最近几轮输出。

2026-12-19 18:01 开始从 `balanced_motion_ppo_003.pt` 启动飞轮。角色在
启动时位于右侧管道口袋：

- 新 apex-jump 恢复把角色从 x≈147.9 逐步移到 x≈122.5，再沿原有路径爬回
  第三层；日志确认恢复到 `(109.0, 174.5)` 后正常开始 RL。
- 更深的 x≈109 死角无法正常走出；兜底是键盘切频道重生：`Esc` → `Enter`
  →方向键→`Enter` 会回到本图顶部出生点。实测成功。
- 药水延迟确认窗口、HUD EXP 跳变防护、`--recover-only` 和飞轮重试都已
  接上；主循环在 ground/top/未知位置恢复失败时都会尝试频道重生。

首轮审查发现另一类死角：角色停在 `dot≈(109.04,179.19)`，最小地图仍把它
归类为第三层，但实际是贴着 R2 绳子/边缘，`switch_floor` 连续 13 次失败，
13 分钟没有 EXP 进度。无击杀惩罚从正常几百膨胀到 1415，PPO value_loss
达到 390，`ppo_004.pt` 因此被拒绝；状态已回滚到 `ppo_003.pt`。

修正：

- 楼层切换连续失败 2 次立即走频道重生；
- RL 模式下角色静止且 120 秒无 EXP 进度也走频道重生；
- 飞轮增加质量门禁（value_loss / mean_reward / 无击杀惩罚 / transitions /
  progress / floor-switch failures），拒绝的 checkpoint 写入
  `*.rejected.json`，不进入下一轮 policy。

随后第二轮刚启动就触发测谎，自动求解器失败，角色进入 Truth Booth；飞轮按
设计停在 `needs_review`。倒计时结束后游戏弹出第二次账号警告，并把角色送到
废弃都市。这属于账号安全事件，不能按“飞轮不停”自动越过。
