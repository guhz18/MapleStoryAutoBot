# 本地视觉强化学习战斗系统（增量）

本模块是**可选、默认关闭**的增量更新。不传 `--rl-policy` 时，控制器不加载 RL
模型、不导入 PyTorch，旧版打怪、喝药、底层休息、Buff、拾取、换层和测谎行为
保持不变。

RL 打开后，职责分为两层：

- **战斗策略**：小模型只看玩家附近的局部裁剪，输出移动、三类攻击和
  单次/连续 Z 拾取；不选择喝药、坐下、测谎或 Buff。
- **安全/监督层**：旧控制器的药水与保命分支、红药耗尽后的底层休息状态机、测谎
  处理，以及独立的多 Buff 调度器。拾取在 RL 模式下同样属于策略输出，旧的
  “机会式 Z / 定时整层清扫”判断在 RL 模式下被禁用，避免非 AI 规则接管拾取。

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
5. 名牌暂时被伤害数字、怪物或掉落物遮挡时，控制器可在 `--rl-occlusion-grace`
   （默认 2.5 秒）内沿用最后一次可见的玩家屏幕位置继续裁剪，并用小地图点位
   位移限制（超过 4 个点位单位则不复用）避免错位。模型看到的仍是局部画面，
   动作仍由模型选择；只有完全无法定位时才回到旧控制器的 `wait`。

## 2. 动作：移动 + 三类攻击 + 单次/连续拾取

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
| 12 | `pickup` | 按一次拾取键（Z） |
| 13 | `pickup_burst` | 连续短按拾取键（默认 6 次，间隔 0.075 秒） |

也就是三类攻击类别，各有“按住”和“单击”两种按键语义；方向键按住直到策略切换，
跳跃是一次按下。`pickup` 和 `pickup_burst` 是模型的两个不同输出，是否拾取、
用单次还是连续 Z 由模型根据局部画面和奖励自行决定。`KeyController` 在切换动作
时只释放不再需要的键；连续拾取动作的 6 次短按之间使用 0.075 秒间隔。

**目标朝向辅助**：默认开启，当策略选择攻击且当前层有攻击范围内的目标时，控制器
先释放当前 RL 按键并短按左/右方向键朝向最近目标（群体攻击选同侧目标更多的
方向），再执行攻击。可用 `--no-rl-auto-face` 关闭。这个朝向步骤是低层控制辅助，
不是策略输出；策略仍只输出移动/攻击/拾取，也不感知小地图或全局坐标。

**不在动作空间里的东西**：喝红/蓝药、坐下/起身、下跳、防御或任意 Buff、测谎
处理、换层与摔落恢复。它们是安全/监督层的职责。因此 RL 策略不会因为“思考药水”
而减少战斗动作，也看不到药水库存；战斗只对视野内的战斗画面负责。拾取列表中的
一次或六次短按都由当前动作一次性执行，不在安全层做触发判断。

## 3. 安全/监督层与战斗模式脱离

### 3.1 喝药

红/蓝药阈值仍在面板“阈值设置”里（默认 HP ≤ 50% 用红药、MP ≤ 0% 用蓝药）。
旧控制器的安全分支会在必要时执行喝药、HUD 二次确认、冷却和失焦保护；RL 的
按住键先释放，喝药动作不会成为策略输出。普通喝药是短暂的 HUD 动作，当前实现
会保留同一 RL episode，喝完后继续战斗（如果已有待关闭的 RL 过渡则仍按安全
边界结束）。药水确认逻辑和“连续三次无回复才标记耗尽”的旧机制保留。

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

### 3.3 测谎、遮挡与拾取

- 准备弹窗被 `capture_checked()` 检测到时，RL 按键先被释放并结束当前 episode，
  然后才进入求解器；求解失败/不确认成功时安全停机，不会在未知画面继续战斗。
- 拾取是 RL 动作空间的一部分：策略输出 `pickup`（一次 Z）或 `pickup_burst`
  （6 次短 Z）。RL 模式下 `loot_opportunity`、`loot_sweep_due` 和旧遍历/恢复
  路径里的 Z 补拾都会被关闭；只有策略动作能触发 Z。
- 名牌被伤害数字、怪物或掉落物遮挡时，控制器只在上述短时间窗口内沿用最后
  已知玩家位置继续把局部画面交给策略；策略仍自行决定移动/攻击/拾取。完全失去
  位置超过窗口后才会回到旧控制器的 `wait`。
- 拾取成功与否不用于触发动作；Windows OCR 只读取系统消息日志中以
  “获取物品/获取金币”开头的回执，作为奖励和统计（见第 5 节）。没有中文 OCR
  或 OCR 失败时只是拾取奖励为 0，策略仍可选择拾取。

### 3.4 Buff

- Buff 是独立调度器，不由战斗策略选择；RL 动作空间没有 Buff。
- 支持**多个** Buff，每个 Buff 有名称、键位、独立周期（默认一个“防御” Buff：
  键 `1`、每 240 秒）。
- 在面板顶部“键位设置”中可增删 Buff、改键和改周期；保存到本地
  `bot/keybinds.json`，带 `--keybinds` 的运行中任务会实时读取。
- 只在玩家可见、未坐下、非底层休息、非失焦时按键；Buff 按键不会结束 RL
  episode。调度器不读取 Buff 图标、剩余时间或冷却，也不确认施放成功。

### 3.5 其余安全分支

换层及下跳、顶层/地面/绳子恢复、组队点击、聊天等仍由旧控制器决定；它们发生时
同样结束当前 RL episode 并释放按键。全局换层路线不属于模型的局部视觉输出范围。
旧的定时整层拾取、机会式拾取、遍历/恢复路径里的补按 Z 在 RL 模式下全部禁用。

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
（小地图点位位移）和通常的 HP/EXP 权重。拾取是模型输出，因此增加了两项奖励：

- `pickup_bonus`：每检测到一条真实拾取回执（系统消息里的“获取物品/获取金币”）
  给一次奖励；单次 Z 与连续 Z 由模型选择。回执用 Windows OCR 读取，只作为奖励
  和统计，不触发或屏蔽任何动作。
- `occlusion_pickup_bonus`：名牌不可见时，策略选择 `pickup` 或
  `pickup_burst` 的当步奖励。它不使用怪物数量做安全门控；是否安全由策略从
  局部画面学习，并继续受 HP 损失、无击杀惩罚、时间成本和死亡惩罚约束。

其余安全动作（喝药、坐下/底层休息、Buff、测谎）没有动作奖励。

空击惩罚（2026-12-19 加入）：攻击动作且最新画面里射程内目标数为 0 时，每步
扣 `whiff_penalty`。系数按 mode 分别为 `balanced=0.35`、`dodge=0.50`、
`berserk=0.20`；攻击动作有目标时仍给 `engage_bonus`，不扣空击。当前无法可靠
读取每刀的真实伤害数字，因此这是基于最新 targets-in-range 的空挥惩罚，不是
逐刀伤害确认。

Motion 历史帧现在默认按 `history_interval=0.10` 秒在动作前高速抓取；每帧都
重新定位玩家，最新帧用于射程判断和自动朝向。`--rl-history-interval 0` 可回退
到旧的相邻决策帧历史；单帧模型忽略该值。完整表、阈值和 dashboard 说明见
`docs/RL_TRAINING_DASHBOARD.md`。

| 模式 | HP 损失权重 | EXP 获得权重 | 时间权重 | 干净击杀 | 无击杀宽限/基础倍率 | 定位 |
|---|---:|---:|---:|---:|---|---|
| `dodge` | 1.8 | 2.0 | 0.04 | 3.5 | 7s / 0.00175 | 少掉血但必须进攻 |
| `balanced` | 0.8 | 2.5 | 0.05 | 2.5 | 7s / 0.0015 | 综合 |
| `berserk` | 0.10 | 3.5 | 0.12 | 1.0 | 6s / 0.002 | 清怪速度优先 |

无击杀惩罚仍按 `rate*overdue + accel*overdue²` 递增，但经过首轮 30 分钟
实机监控后，rate/accel 缩到原来的 1/20。原来单次 30 分钟 rollout 的无击杀
惩罚累计约 4800（占总 reward 99% 以上），PPO value loss 到 448，模式权重
几乎被淹没；缩放后保留 anti-kite 压力，同时让 HP/EXP/时间/拾取和模式差异
重新成为有效梯度。

拾取附加权重：

| 模式 | `pickup_bonus` | `occlusion_pickup_bonus` |
|---|---:|---:|
| `dodge` | 0.25 | 0.15 |
| `balanced` | 0.25 | 0.15 |
| `berserk` | 0.20 | 0.10 |

完整权重在 `MODE_WEIGHTS`。训练顺序是先以 `balanced` 为基准，再复制 checkpoint
分别用 `dodge` / `berserk` 权重继续采集和 PPO 微调。

## 6. 训练流程

这是一个**离线批量 PPO**流程：实机按当前 checkpoint 采样并记录轨迹，停止采集后
由 CPU 脚本做 PPO 更新，下一轮再采样。数据格式为压缩 npz（输入裁剪、aux、动作、
奖励、done、logprob、value）。

1. **旧策略专家数据**：`--rl-expert-dir <目录>` 记录旧模型作出的、可映射为移动/
   攻击/拾取动作的决定；药水、坐下、Buff、drop 等动作不计入战斗动作集。
   旧版 14 动作专家数据可用 `scripts/rl_migrate_expert.py` 转换：旧 `pickup`
   标签映射为 `pickup_burst`，`drop` 丢弃，`prev_action` one-hot 会按新动作集
   重建。
2. **BC 热启动**：`scripts/rl_bc.py` 用专家数据训练动作分类头，给 RL 一个能打怪
   的起点。专家标签只有连续拾取；`--pickup-single-fraction 0.5` 会把一半
   `pickup_burst` 标签作为单次 `pickup` 的合法低层变体来播种，RL 之后决定哪种
   执行更好。当前输入 96×72，动作 14 类，aux 长度为 2+14。
3. **RL rollout**：`--rl-policy <checkpoint> --rl-mode <mode> --rl-record-dir <目录>`
   运行。只有旧策略仍准备做本地战斗/移动时才由 RL 接管；安全动作仍走旧逻辑。
4. **PPO 更新**：`scripts/rl_train.py` 读取 rollout，GAE + clipped surrogate 更新
   actor/critic，输出 checkpoint 和 report。
   `scripts/rl_ppo_cycle.py` 可把“启动实机采集 + 自动随后 PPO 更新”串成一条命令。
5. **模式微调**：以 `balanced` 为基座分别训练 `dodge`、`berserk`，每轮用
   `scripts/rl_report.py` 查看 kills/clean_kills、HP 损失、无击杀惩罚、移动成本、
   拾取与速率。旧的 14 动作数据集/模型在 `bot\rl_data\archive\` 存档，不与
   新动作空间混用。

### 命令示例

以下用 `<RL_ROOT>` 代指数据/模型根目录。默认使用仓库内已忽略的
`bot\rl_data` / `bot\rl_models`；目录约定见 `bot\rl_models\README.md`。当前
数据只有几十 MB，不需要搬到外置盘；只有 GB 级数据集才移到外部盘。

```powershell
# 1) 专家数据采集（新版动作映射；结束时 flush）
.\.venv\Scripts\python.exe .\bot\admin_client.py run bot/run_bot.py `
  --settings bot/tuning.json --keybinds bot/keybinds.json --seconds 900 `
  --rl-expert-dir '<RL_ROOT>\datasets\expert\YYYYMMDD_HHMM'

# 2) 行为克隆初始化
.\.venv\Scripts\python.exe .\scripts\rl_bc.py `
  --dataset '<RL_ROOT>\datasets\expert\YYYYMMDD_HHMM' `
  --output '<RL_ROOT>\models\bc\bc.pt' --epochs 40 `
  --pickup-single-fraction 0.5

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
- RL 输入是局部裁剪（单帧或 motion 历史帧）和 HP/MP/上一动作，不含小地图；
  motion 历史帧的实时采样与 PPO 说明见 `docs/RL_TRAINING_DASHBOARD.md`；全局换层/寻路继续由旧控制器
  负责，`up`/`down`/`jump` 只用于局部爬绳/位移。
- 普通喝药锁定 RL 按键但保留同一 episode；红药底层休息、测谎、完全失去玩家
  定位、换层/恢复/组队/聊天等模式切换会结束 episode。Buff 刷新和模型自己的
  拾取动作不会结束 episode。
- 拾取奖励依赖系统消息 OCR；中文 OCR 不可用时该奖励变为 0。回执按当前可见
  文本的增量计数，极快速连续弹回或同一文本被遮挡时可能少计；它从不决定动作。
- 名牌遮挡时沿用上次玩家位置最多 2.5 秒，并用小地图定位位移不超过 4 个点位
  单位来限制错位；场景切换/死亡/长时间丢失仍会结束 RL。遮挡本身没有额外输入
  位，模型看到的是带遮挡物的局部画面。
- 蓝药耗尽、MP 不足时尚未实现动作屏蔽或底层休息；RL 策略可能继续尝试需要 MP 的
  强力/群体攻击，命中/施放失败会由环境反馈和奖励间接惩罚。红药底层休息已接入。
- Buff 只按固定周期按键，不读取 Buff 图标、剩余时间、冷却或施放结果；红/蓝药
  存量也仍是“连续三次观察无回复”的推断，不做库存 OCR。
- 当前模型必须在动作空间变化后重新做 BC/PPO；旧 checkpoint 会因动作名称不匹配
  拒绝加载。模型/训练数据在项目内的忽略目录（或 GB 级数据的外部盘），不在源码
  发布包中。

## 8. 本轮本地训练记录（截至 2026-12-18）

本机训练数据和中间产物位于项目内 `bot\rl_data` / `bot\rl_models`；详细进程
记录见 `bot\rl_models\reports\training_summary_20261218.md`。旧的 12 动作模型/数据
在 `bot\rl_data\archive\`，旧奖励首轮实验在
`bot\rl_data\archive\2026-12-18-pre-reward-rebalance/`。

- 新专家数据共 6503 个样本：旧 704（含 65 个 pickup 标签）、旧 smoke 155、
  新动作实机 1361、长时实机 4283。BC 50 epochs，最佳验证准确率 0.798。
  模型：`bot\rl_models\models\bc\bc_pickup_20261218_1024.pt`。
- 30 分钟旧奖励诊断：3715 步、14 次进度、HP 损失 210、EXP +7.63；无击杀惩罚
  累计 4847，占总 reward 99%，PPO value loss 448。随后将无击杀 penalty 的
  rate/accel 缩放为原来的 1/20，再采集 30 分钟新奖励数据（3619 步、EXP +7.63、
  HP 损失 223、OCR 拾取 593、遮挡步 87/其中拾取尝试 7）；PPO 更新 value loss
  降到 1.93。当前新奖励 balanced 候选模型为
  `bot\rl_models\models\balanced\balanced_pickup_001.pt`。
- 同窗口旧版自动决策基线（20261218_1005_long 录制时的 30 分钟）：EXP
  0.284%/分钟、HP 损失 4.71/分钟（旧版无 OCR 拾取计数）。上述 BC/PPO 仍需要
  更长评估才能判定是否达到验收标准。dodge/berserk 最终模型尚未完成。
- **训练被账号安全事件中断（2026-12-18 11:33）**：一次测谎仪在 RL 动作执行中
  出现，自动求解失败，角色进入 Truth Booth 后被送到“废弃都市”，随后出现游戏
  警告“使用测谎仪后 发现你使用过非法程序。再次被发现你会被封闭账号。”。
  控制器已结束 RL episode、释放按键、保存证据并暂停；没有继续自动训练。需要
  人工把角色放回“堕落主义”并确认是否继续承担再次触发检测的账号风险后，才能
  恢复长时间训练。
- **恢复尝试（2026-12-18 12:xx）**：在账号警告仍有效、自动训练保持停止的前提
  下，管理员界面恢复工具把角色从“废弃都市”移回了 103010000“废都南方工地”。
  角色到达该地图的脚手架区域后，我没有继续强行操作；仍未进入目标猎场
  103010001“坠落主义”。本段期间没有启动任何 RL/BC/PPO 训练或评估，也没有
  把旧的 balanced 候选当作最终验收。下一步仍需要人工把角色送入目标地图，并
  明确是否接受再次触发测谎检测的账号风险。

### 2026-12-19 训练批次（进行中，未验收）

详细指标、路径和阻塞记录见 `bot\rl_models\reports\training_campaign_20261219.md`。

- 新增 expert 3,906 条（30 分钟 legacy 采集），累计 10,409 条；新 BC 训练 80
  epochs，最佳验证准确率 0.8377。账号风险警告仍在，但用户已明确表示接受风险
  继续训练；02:58 后共遇到三次测谎检测，求解器均通过，未观察到新的账号警告。
- 36 级 30 分钟窗口：legacy 基线 EXP 0.271%/分钟、逐动作统计的 gross HP
  损失 4.62/分钟、13 次 EXP 进度；新 BC 为 0.268%/6.27/14；40 epochs 的
  `balanced_pickup_002.pt` 为 0.281%/3.57/14，`balanced_pickup_003.pt` 为
  0.281%/4.27/14。当前 balanced 首选 002。
- 角色在 05:27 左右升到 37 级。`dodge_pickup_001.pt`（40 epochs）在 37 级
  30 分钟评估为 EXP 0.241%/分钟、HP 损失 2.80/分钟、12 次进度；
  `berserk_pickup_001.pt`（40 epochs）评估在第 27.4 分钟因角色落到坠落主义
  底部大管道处提前停止（0.234%/分钟、HP 3.10/分钟、11 次进度）。旧控制器
  的底部恢复到该位置反复卡住；当前没有 bot 任务运行。需要人工把角色移回可
  战斗层/目标地图后，才能补 37 级 legacy 基线、完整 berserk 评估，并继续多
  地图验证。此批次尚未完成验收，E: 盘未使用。

### 2026-12-19 reward/输入/训练面板（调试基础设施）

用户要求完整展示 reward 系数、角色附近裁剪范围，并加入运动历史输入和
仅训练者使用的实时调试面板。实现细节、完整 15 项 reward 表和裁剪几何见
[RL_TRAINING_DASHBOARD.md](RL_TRAINING_DASHBOARD.md)。

- 旧 `single` 单帧档位和原有 checkpoint 保留；新增 `motion` 档位，输入为
  过去 `T` 帧 RGB 的通道堆叠（当前由 CLI/checkpoint 的 `history_frames`
  定义，`T≥2`）。旧的单帧模型可通过 `--history-frames 2` 升级第一层卷积后
  继续 BC；当前训练面板在 `scripts/rl_dashboard.py`。
- dashboard 默认读取 `bot/rl_models/runtime/training_status.json`，训练脚本
  会逐 epoch 写入；live rollout 需显式 `--rl-debug-dir`。面板显示阶段、
  epoch/指标、输入尺寸与实测间隔、sample frames、以及三种 mode 的 reward
  系数表。
- 新增 `whiff_penalty`：攻击动作在最新画面射程内没有目标时扣分；balanced /
  dodge / berserk 分别为 0.35 / 0.50 / 0.20。不能可靠读取逐刀伤害数字，
  因此按最新 targets-in-range 做空挥惩罚，不是逐刀伤害确认。
- Motion 实机采样新增 `RlConfig.history_interval`，默认 0.10 秒：动作前按
  0.1 秒目标间隔抓取 T 帧，每帧重新定位玩家；最新帧同时用于 targets-in-range
  和自动转向，避免额外抓帧造成假空击。`--rl-history-interval 0` 可回退决策帧。
  60 秒实机 smoke 实测历史帧间隔约 0.107–0.111 秒。旧的 `single` 模型和
  相邻决策帧 motion 模型仍保留。
- 用户恢复角色后，13:11 启动了第一组高速 Motion balanced PPO：先用
  `balanced_pickup_002` 升级得到的零历史通道 motion seed 采集 live rollout，
  结束后自动运行 40 epochs PPO。该组已完成，但结果只是带污染的首轮候选：
  2,033 transitions、8 个 tracker 进度事件、实际 HUD EXP 约 +6.6 个百分点；
  约 13:34 HP/MP 药水耗尽后休息到 30 分钟结束。13:20 附近一次窗口焦点损失
  导致 EXP 瞬时误读 1.61% 并在下一帧恢复，产生 31.72 点的假进度和 `reward=78.96`
  的离群 transition，抬高了本组 PPO value loss (5.65)。已加入非升级单步 EXP
  跳变 >15 点的 HUD 噪声防护；下一组需补药并重新采集。最终验收仍未完成。
- 补药后重跑了干净训练链：第一组干净 seed 采集 1,656 transitions、9 次进度、
  HP 损失 70、空击 143/1180，PPO 得 `balanced_motion_ppo_002.pt`（value loss
  1.67）。第二组用 `ppo_002` 评估，2,041 transitions、10 次进度、HP 损失 104、
  空击 134/1440（9.3%），得到 `balanced_motion_ppo_003.pt`（value loss 5.12）。
  PPO 002 降低了空击率，但进度/HP 未明显改善，仍未达到验收目标。第二组期间
  补药后增加药水延迟确认窗口，避免了上一组“红药耗尽”的误判；角色结束时又落在
  右侧管道 ground-right 口袋，已在后续恢复中处理。PPO 003 正在评估。
- 右侧管道口袋和顶层恢复已接入自动脱困：apex-jump 尝试后仍失败时，用
  `Esc → Enter → 方向键 → Enter` 切换频道，让角色重生在本地图顶部出生点，
  再执行顶层下跳。新增 `--recover-only` 支持飞轮先恢复再重试。
- `scripts/rl_flywheel.py` 已启动为持续循环：每轮 live rollout 30 分钟，
  PPO 40 epochs，输出直接成为下一轮 policy；失败时先在同 rollout 上重试
  PPO，再走 `--recover-only` 恢复。STOP/F9、失败测谎或账号警告会停下等待
  人工确认。状态写入 `bot/rl_models/runtime/flywheel_balanced_state.json`，
  面板新增 Flywheel 卡片。PPO 003 正在作为第一轮被评估。
- 首轮评估（PPO 003）被 R2 绳/楼层切换死角污染：角色约 13 分钟没有进度，
  无击杀惩罚膨胀至 1415、PPO value_loss 390.78。`ppo_004.pt` 已拒绝，
  状态回滚到 `ppo_003.pt`。已增加楼层切换连续失败/静止无进展的频道重生
  兜底和飞轮质量门禁。
- 随后启动的第二轮在开局触发了测谎，自动求解器失败（`outcome=failed`），
  角色进入 Truth Booth；倒计时结束后游戏弹出第二次账号警告并把角色送到
  废弃都市。飞轮状态为 `needs_review`，未再自动启动。需要人工处理角色和
  账号安全后再决定是否继续；这是有意设置的安全停止。
- `scripts/rl_ppo_cycle.py` 把采集 + PPO 串成一条命令；用法见
  `RL_TRAINING_DASHBOARD.md` 第 5 节。
