# RL 训练阶段报告（2026-12-18）

本报告记录“拾取回到战斗模型输出”之后的训练。所有数据与模型现在都留在项目目录：

- 数据：`bot/rl_data/`
- 模型/报告/配置快照：`bot/rl_models/`
- 旧 12 动作 RL 数据与模型：`bot/rl_data/archive/2026-12-18-pre-pickup-actions/`
- 旧奖励首轮 30 分钟实验：`bot/rl_data/archive/2026-12-18-pre-reward-rebalance/`
- 测谎失败中断的 rollout：`bot/rl_data/archive/2026-12-18-lie-detector-pause/`

当前代码提交：`3246d37`（`main`）；当前产物清单：
`bot/rl_models/reports/training_manifest_20261218.json`。

## 1. 本轮修正

- RL 动作空间加入 `pickup`（一次 Z）和 `pickup_burst`（6 次短 Z），共 14 类。
- RL 模式下旧的机会式拾取、整层清扫、A 字架/恢复路径补按 Z 全部关闭；
  `tap_pickup()` 在 RL 会话存在时直接拒绝。旧模式默认行为保留。
- 名牌遮挡时控制器可沿用最后已知玩家位置，最长 `--rl-occlusion-grace`
  秒，并限制小地图点位位移不超过 4 个点位单位；策略继续自主选择动作。
- 用 Windows OCR 读取系统消息里的“获取物品/获取金币”回执，作为**奖励和统计**
  的拾取证据；OCR 不触发、不屏蔽、不覆盖任何动作。模型负责所有 Z。
- 新增 `pickup_bonus` 与 `occlusion_pickup_bonus`；普通喝药短暂锁定按键后保留
  同一 episode，干药底层休息和测谎失败仍结束 episode。
- 专家标签迁移保留旧 pickup，映射为 `pickup_burst`；BC 可用
  `--pickup-single-fraction` 把一部分旧标签播种为单次 `pickup`。
- RL rollout 的写入分块从 512 步提高到 8192 步，避免常规长会话在文件边界
  被截断；修复了不存在目录时 `RolloutRecorder` 不建立目录导致专家数据丢失
  的问题。
- 根据长会话监控把无击杀惩罚的 rate/accel 缩到原来的 1/20。旧系数下 30 分钟
  rollout 无击杀惩罚累计 4847（占总 reward 99%）、PPO value loss 448；缩放后
  30 分钟 rollout 无击杀惩罚 248、value loss 1.93。

## 2. 数据

| 来源 | 样本 | 说明 |
|---|---:|---|
| 旧 14 动作专家（archive 060301） | 704 | 含 65 个 pickup，迁移为 pickup_burst |
| 旧 smoke | 155 | 13 动作，无 pickup |
| 新动作实机专家（0335） | 1361 | 无 pickup |
| 本轮长时专家（1005_long） | 4283 | 含 363 个 pickup_burst |
| 合计 | 6503 | |

- BC：50 epochs，训练 5853 / 验证 650；最佳验证准确率 **0.798**；模型
  `models/bc/bc_pickup_20261218_1024.pt`。
- 新奖励 balanced 30 分钟 RL rollout（`rollouts/balanced/20261218_1103_base`）：
  3619 步、EXP +7.63、HP 损失 223、进度事件 13、OCR 拾取 593、遮挡步 87、
  遮挡内拾取尝试 7、无击杀惩罚 248。
- 旧奖励 30 分钟 rollout（`archive/2026-12-18-pre-reward-rebalance`）：
  3715 步、EXP +8.43、HP 损失 210、OCR 拾取 598、无击杀惩罚 4847。它用于诊断
  并触发了奖励重标定，不作为最终训练集。
- 同日旧控制器 30 分钟基线（1005_long 专家采集窗口）：
  EXP 0.284%/分钟、HP 损失 4.71/分钟（旧控制器不做逐件 OCR 拾取计数）。
  RL/BC 当前 EXP 约 0.25%/分钟、HP 损失约 7.4/分钟，尚未达到“优于旧决策”
  的验收标准。

## 3. 模型与训练

- BC：`models/bc/bc_pickup_20261218_1024.pt`（mode=balanced）。
- balanced PPO 候选：`models/balanced/balanced_pickup_001.pt`，由
  `20261218_1103_base` 上 6 个 PPO epoch 得到，value_loss 1.93。
- 尚未完成：该候选的独立评估、dodge 微调、berserk 微调、最终模型验收。

## 4. 账号安全中断

2026-12-18 11:33 左右，PPO 候选评估 session 中触发测谎仪；求解器报告
`WAIT box=None` 随后 `dark aftermath`，失败。角色被送入 Truth Booth，倒计时
结束后进入“废弃都市”，并弹出警告：

> 使用测谎仪后 发现你使用过非法程序。再次被发现你会被封闭账号。

控制器在检测到求解失败时已经释放 RL 按键、保存证据并暂停；没有继续自动训练。
警告弹窗随后通过管理员恢复点击关闭；当时角色在“废弃都市”，不在原
“堕落主义”地图。之后在账号警告仍有效、自动训练保持停止的前提下，管理员
界面恢复工具又把角色送进了 103010000“废都南方工地”，但只到达脚手架区域，
仍未进入目标 103010001“坠落主义”。期间没有重新启动任何 RL 采集、BC/PPO
训练或评估会话。

证据：`bot/captures/lie_detector_20261218_113322.png`、
`bot/captures/lie_20261218_113322/final.jpg`（Truth Booth 倒计时）、
`bot/captures/warning_after_lie_20261218_1140.png`。

要继续长时间训练，需要先把角色放回“堕落主义”地图，并确认可以承担再次触发
测谎检测/账号封禁的风险。自动训练在完成这些条件前保持停止。

## 5. 当前待办

- 完成 balanced 新奖励 PPO 候选的实机评估并确定基座。
- 从基座训练 dodge / berserk，并进行足够长的评估。
- 修复/加固测谎求解与失败恢复；至少在重启训练前增加人工确认。
- 重新创建最终 manifest 与最终模型副本（当前 `models/final/` 为空）。
- 审查训练报告、奖励权重与配置快照后提交/发布。
