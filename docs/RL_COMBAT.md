# 本地视觉强化学习战斗系统（增量）

本模块是**可选、默认关闭**的增量更新。不传 `--rl-policy` 时，控制器不加载 RL
模型、不导入 PyTorch，旧版打怪、喝药、底层休息、Buff、拾取、换层和测谎行为
保持不变。

RL 打开后，职责分为两层：

- **战斗策略**：小模型只看玩家附近的局部裁剪，输出移动和三类攻击，不选择喝药、
  坐下、拾取、测谎或 Buff。
- **安全/监督层**：旧控制器的药水与保命分支、红药耗尽后的底层休息状态机、测谎
  处理，以及独立的多 Buff 调度器；这些逻辑在战斗策略之外运行，必要时主动结束
  RL episode 并释放按键。

模型完全在本机 CPU 上训练和推理，不依赖云服务。基础依赖不包含 PyTorch；可选
依赖见根目录 `requirements-rl.txt`。

## 1. 输入

1. 用现有 `Vision.find_player()`（名牌模板匹配）找到角色屏幕位置。
2. 以名牌中心下方 `player_y_offset`（默认 70 像素）为中心，裁剪玩家周围的局部
   画面。默认裁剪 **640×480** 原生像素，可用 `--rl-crop-width`、
   `--rl-crop-height`、`--rl-crop-y-offset` 调整。
3. 无论裁剪多大，都插值到固定的模型输入 **96×72 RGB**；输入尺寸由 checkpoint
   固定。
4. 输入还包含 `HP/100`、`MP/100` 和上一次 RL 动作 one-hot。模型不接收整窗截图、
   小地图或全局坐标，图像部分始终只是玩家附近的一小片。

## 2. 动作：移动 + 三类攻击

模型输出一个离散分类：

| id | 动作 | 语义 |
|---:|---|---|
| 0 | `noop` | 释放全部 RL 按住的键 |
| 1 | `left` | 持续按住左，直到下一次动作改变 |
| 2 | `right` | 持续按住右 |
| 3 | `up` | 持续按住上（爬绳/梯等） |
| 4 | `down` | 持续按住下 |
| 5 | `jump` | 单击跳跃键 |
| 6 | `normal_attack_hold` | 持续按住普通攻击 |
| 7 | `normal_attack_tap` | 单击普通攻击 |
| 8 | `strong_attack_hold` | 持续按住强力攻击 |
| 9 | `strong_attack_tap` | 单击强力攻击 |
| 10 | `group_attack_hold` | 持续按住群体攻击 |
| 11 | `group_attack_tap` | 单击群体攻击 |

也就是三类攻击类别，各有“按住”和“单击”两种按键语义；方向键按住直到策略切换，
跳跃是一次按下。`KeyController` 在切换动作时只释放不再需要的键。

**目标朝向辅助**：默认开启，当策略选择攻击且当前层有攻击范围内的目标时，控制器
先释放当前 RL 按键并短按左/右方向键朝向最近目标（群体攻击选同侧目标更多的
方向），再执行攻击。可用 `--no-rl-auto-face` 关闭。这个朝向步骤是低层控制辅助，
不是策略输出；策略仍只输出移动/攻击，也不感知小地图或全局坐标。

**不在动作空间里的东西**：喝红/蓝药、坐下/起身、拾取、下跳、防御或任意 Buff、
测谎处理、换层与摔落恢复。它们是安全/监督层的职责。因此 RL 策略不会因为“思考
药水”而减少战斗动作，也看不到药水库存；战斗只对视野内的战斗画面负责。

## 3. 安全/监督层与战斗模式脱离

### 3.1 喝药

红/蓝药阈值仍在面板“阈值设置”里（默认 HP ≤ 50% 用红药、MP ≤ 0% 用蓝药）。
旧控制器的安全分支会在必要时执行喝药、HUD 二次确认、冷却和失焦保护；RL 策略
因此被短暂暂停，且该动作永远不会成为策略输出。药水确认逻辑和“连续三次无回复
才标记耗尽”的旧机制保留。

### 3.2 红药耗尽后的底层休息

当红药耗尽且 HP 低于休息阈值（默认 65%）时：

1. RL 动作立即结束，所有按住的方向/攻击键释放；
2. 安全层下落到最底层安全平台，按坐姿键坐下；
3. 一直休息到 **HP 和 MP 都到 100%**，期间不读取背包、不按固定计时器提前起身；
4. 站立后返回狩猎层，下一次满足条件时 RL 重新开始新的 episode。

进入休息时日志会显示 `RL combat suspended: potion/rest safety mode`。休息期间
战斗策略不运行；如果在 20 秒内无法到达底层，旧控制器回退到普通红药耗尽保命
逻辑。蓝药耗尽目前不会触发底层休息；旧模式的 MP 门槛/Ctrl 回退只作用于旧决策，
RL 动作空间目前没有根据蓝药/MP 屏蔽技能动作，策略可能继续选择消耗 MP 的技能。

### 3.3 测谎与拾取

- 准备弹窗被 `capture_checked()` 检测到时，RL 按键先被释放并结束当前 episode，
  然后才进入求解器；求解失败/不确认成功时安全停机，不会在未知画面继续战斗。
- 拾取（机会式 Z 连按与定时整层清扫）由安全层执行，RL 动作空间已移除拾取。拾取
  动作进入旧控制器后也会结束当前 RL episode；定时清扫和路过拾取等逻辑保留。

### 3.4 Buff

- Buff 是独立调度器，不由战斗策略选择；RL 动作空间没有 Buff。
- 支持**多个** Buff，每个 Buff 有名称、键位、独立周期（默认一个“防御” Buff：
  键 `1`、每 240 秒）。
- 在面板顶部“键位设置”中可增删 Buff、改键和改周期；保存到本地
  `bot/keybinds.json`，带 `--keybinds` 的运行中任务会实时读取。
- 只在玩家可见、未坐下、非底层休息、非失焦时按键；Buff 按键不会结束 RL
  episode。调度器不读取 Buff 图标、剩余时间或冷却，也不确认施放成功。

### 3.5 其余安全分支

换层及下跳、顶层/地面/绳子恢复、组队点击、聊天、定时整层拾取等仍由旧控制器
决定；它们发生时同样结束当前 RL episode 并释放按键。全局换层路线不属于模型
的局部视觉输出范围。

## 4. 键位设置（GUI）

顶部“键位设置”打开模态窗口，可调整以下全部输出键位：

| 逻辑动作 | 旧版默认键 |
|---|---|
| 左/右/上/下 | 方向键 |
| 跳跃 | Alt |
| 普通攻击 | Ctrl |
| 强力攻击 | X |
| 群体攻击 | C |
| HP 药水 / MP 药水 | Delete / Insert |
| 拾取 | Z |
| 坐下/起身 | `=` |
| Buff | 可多个，默认键 `1`，默认周期 240 秒 |

键位值来自 `bot.winio.VK` 支持的方向键、`ctrl`/`alt`/`shift`、`space`、
`insert`/`delete`、`home`/`end`/`pgup`/`pgdn`、`f1`–`f8`/`f10`–`f12`、字母、
数字以及 `=`、`-`。`f9` 保留为控制器的紧急停止键，不能用作输出键位。
校验会拒绝重复键位、未知键位、非数字/非有限/越界的 Buff 周期；每个 Buff 名称
最长 32 个字符，最多 16 个 Buff。

保存为 `bot/keybinds.json`（已忽略，不入 Git/发布包）。面板启动任务时传
`--keybinds`；控制器在运行中检测到文件变化会先释放旧键位，再切换新键位并更新
Buff 调度。`--no-humanize` 的使用不影响键位层。F9 停止键、聊天输入所需的
Enter/Esc 以及测谎鼠标操作是控制器/界面固定输入，不在该热键表内；同样，控制器
只按下你配置的键，**不会改游戏客户端里的按键绑定**，游戏内仍需把技能/药水放在
对应键上。

## 5. 奖励与三种模式

`bot/rl/rewards.py` 按每个 RL 决策步计分。基础项：

```
reward = -w_hp * HP损失 + w_exp * EXP获得 - w_time * 实际耗时
         + w_level * 升级奖励 - w_death * 死亡惩罚
```

追加 shaping：以真实 wall time 计算的**递增无击杀惩罚**（超过宽限时间后按
`rate*overdue + accel*overdue²`）、**干净击杀/干净攻击**奖励、**移动成本**
（小地图点位位移）和通常的 HP/EXP 权重。拾取、休息、Buff 等安全动作不再由
RL 策略输出，因此不会为了这些动作给策略一个可刷的动作奖励。

| 模式 | HP 损失权重 | EXP 获得权重 | 时间权重 | 干净击杀 | 无击杀宽限/基础倍率 | 定位 |
|---|---:|---:|---:|---:|---|---|
| `dodge` | 1.8 | 2.0 | 0.04 | 3.5 | 7s / 0.035 | 少掉血但必须进攻 |
| `balanced` | 0.8 | 2.5 | 0.05 | 2.5 | 7s / 0.03 | 综合 |
| `berserk` | 0.10 | 3.5 | 0.12 | 1.0 | 6s / 0.04 | 清怪速度优先 |

完整权重在 `MODE_WEIGHTS`。训练顺序是先以 `balanced` 为基准，再复制 checkpoint
分别用 `dodge` / `berserk` 权重继续采集和 PPO 微调。

## 6. 训练流程

这是一个**离线批量 PPO**流程：实机按当前 checkpoint 采样并记录轨迹，停止采集后
由 CPU 脚本做 PPO 更新，下一轮再采样。数据格式为压缩 npz（输入裁剪、aux、动作、
奖励、done、logprob、value）。

1. **旧策略专家数据**：`--rl-expert-dir <目录>` 记录旧模型作出的、可映射为移动/
   攻击动作的决定；药水、坐下、Buff、拾取、drop 等安全动作不计入战斗动作集。
   旧版 14 动作专家数据可用 `scripts/rl_migrate_expert.py` 转换：拾取/drop
   标签会丢弃，`prev_action` one-hot 会按新动作集重建。
2. **BC 热启动**：`scripts/rl_bc.py` 用专家数据训练动作分类头，给 RL 一个能打怪
   的起点。
3. **RL rollout**：`--rl-policy <checkpoint> --rl-mode <mode> --rl-record-dir <目录>`
   运行。只有旧策略仍准备做本地战斗/移动时才由 RL 接管；安全动作仍走旧逻辑。
4. **PPO 更新**：`scripts/rl_train.py` 读取 rollout，GAE + clipped surrogate 更新
   actor/critic，输出 checkpoint 和 report。
5. **模式微调**：以 `balanced` 为基座分别训练 `dodge`、`berserk`，每轮用
   `scripts/rl_report.py` 查看 kills/clean_kills、HP 损失、无击杀惩罚、移动成本、
   拾取与速率。旧的 14 动作数据集/模型在 `E:\MapleStoryAutoBot-RL\archive\`
   存档，不与新动作空间混用。

### 命令示例

以下用 `<RL_ROOT>` 代指数据根目录。本机当前的根目录为
`E:\MapleStoryAutoBot-RL`（目录约定见该目录内的 `README.md`）；也可以指向仓库内
已忽略的 `bot\rl_data` / `bot\rl_models`。

```powershell
# 1) 专家数据采集（新版动作映射；结束时 flush）
.\.venv\Scripts\python.exe .\bot\admin_client.py run bot/run_bot.py `
  --settings bot/tuning.json --keybinds bot/keybinds.json --seconds 900 `
  --rl-expert-dir '<RL_ROOT>\datasets\expert\YYYYMMDD_HHMM'

# 2) 行为克隆初始化
.\.venv\Scripts\python.exe .\scripts\rl_bc.py `
  --dataset '<RL_ROOT>\datasets\expert\YYYYMMDD_HHMM' `
  --output '<RL_ROOT>\models\bc\bc.pt' --epochs 30

# 3) 一段 RL rollout（需要 torch）
.\.venv\Scripts\python.exe .\bot\admin_client.py run bot/run_bot.py `
  --settings bot/tuning.json --keybinds bot/keybinds.json --no-humanize --seconds 180 `
  --rl-policy '<RL_ROOT>\models\bc\bc.pt' --rl-mode balanced `
  --rl-record-dir '<RL_ROOT>\datasets\rollouts\balanced\YYYYMMDD_HHMM'

# 4) 批量 PPO 更新
.\.venv\Scripts\python.exe .\scripts\rl_train.py `
  --dataset '<RL_ROOT>\datasets\rollouts\balanced\YYYYMMDD_HHMM' `
  --model '<RL_ROOT>\models\bc\bc.pt' `
  --output '<RL_ROOT>\models\balanced\balanced_001.pt' --mode balanced

# 5) 统计
.\.venv\Scripts\python.exe .\scripts\rl_report.py `
  '<RL_ROOT>\datasets\rollouts\balanced\YYYYMMDD_HHMM'
```

`bot/rl_data/`、`bot/rl_models/` 和 `bot/keybinds.json` 在 `.gitignore` 中排除。
RL 目录里的 `summary_*.json` 含击杀、干净击杀、掉血、无击杀惩罚、移动量和速度；
`bot/logs/job_*.log` 含逐步动作、Buff 刷新与安全模式日志。外部盘归档和本机配置
备份不随仓库/发布包分发。

## 7. 已知限制

- 专家数据的攻击标签来自旧策略的高层动作，没有记录攻击朝向；当前默认靠控制器的
  目标朝向辅助执行攻击，也可用 `--no-rl-auto-face` 让策略自行从移动动作与奖励中
  学习朝向。训练统计中的攻击/奖励仍按模型选择的动作计算。
- RL 输入只有局部裁剪和 HP/MP/上一动作，不含小地图；全局换层/寻路继续由旧控制器
  负责，`up`/`down`/`jump` 只用于局部爬绳/位移。
- 安全层每次喝药、拾取或进入恢复都会结束当前 RL episode；Buff 刷新不会。训练
  统计里的 episode 数包含这些安全边界。
- 蓝药耗尽、MP 不足时尚未实现动作屏蔽或底层休息；RL 策略可能继续尝试需要 MP 的
  强力/群体攻击，命中/施放失败会由环境反馈和奖励间接惩罚。红药底层休息已接入。
- Buff 只按固定周期按键，不读取 Buff 图标、剩余时间、冷却或施放结果；红/蓝药
  存量也仍是“连续三次观察无回复”的推断，不做库存 OCR。
- 当前模型必须在动作空间变化后重新做 BC/PPO；旧 checkpoint 会因动作名称不匹配
  拒绝加载。模型/训练数据在本地盘/E: 盘，不在源码发布包中。

## 8. 本轮本地训练记录（2026-12-18）

本机训练数据和中间产物位于 `E:\MapleStoryAutoBot-RL`；详细 session 记录见
`reports/training_summary_20261218.md`。最终模型复制在
`models\final\`：`bc.pt`、`balanced.pt`、`dodge.pt`、`berserk.pt`。

- 专家数据：旧 14 动作转换 639 个样本 + 新动作实机 1361 个样本，共 2000 个；
  BC 最佳验证准确率 0.78。
- 综合基座：最终选用 `balanced_001`（重新用其 auto-face rollout 评估，比对
  `balanced_002/003` 后保留）。两段 auto-face rollout 共 808 步、4 次击杀；
  未启用 auto-face 的两段共 934 步、3 次击杀。该基座在 20261218_0344 的
  BC-policy rollout 上开始训练。
- `dodge.pt`：从综合基座用 403 步 dodge rollout 微调；之后 341 步评估为
  2 次击杀、15 HP 损失。`berserk.pt`：从同一基座用 474 步 berserk rollout
  微调；之后 321 步评估为 1 次击杀、5 HP 损失。
- 当前训练仍是小样本初期结果：每个模式只有 1 次微调 rollout，模式差异噪声较
  大；reward 的无击杀惩罚在长安全间隙后会很大，部分 PPO value loss 偏高。
  后续应补充更多实机数据、考虑限制/缩放单步无击杀惩罚，并单独验证关闭
  auto-face 时的策略能力。
