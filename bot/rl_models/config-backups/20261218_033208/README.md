# MapleStoryAutoBot RL 训练盘

本目录放在 One Touch 移动硬盘 `E:` 上，用于保存体积较大的 RL 训练数据集、模型和报告；不进入 Git，也不进入源码发布包。

## 目录约定

- `datasets/expert/<日期时间>/`：旧策略专家示范数据，用于行为克隆（BC）。
- `datasets/rollouts/<mode>/<日期时间>/`：RL 采集轨迹；`mode` 为 `balanced`、`dodge` 或 `berserk`。
- `models/<mode>/`：对应模式 checkpoint；`models/bc/` 保存 BC 初始化模型。
- `reports/`：每轮训练的报告 JSON、对照表和临时分析结果。
- `config-backups/`：重要训练配置快照（`tuning.json`、`keybinds.json`、奖励权重等）。
- `archive/2026-12-18-pre-safety-redesign/`：改版前的旧动作空间数据/模型，只作存档，不再与新动作空间混用。

## 使用示例

```powershell
# 采集专家数据
.\.venv\Scripts\python.exe .\bot\admin_client.py run bot/run_bot.py `
  --settings bot/tuning.json --keybinds bot/keybinds.json --seconds 900 `
  --rl-expert-dir E:\MapleStoryAutoBot-RL\datasets\expert\20261218_0400

# 采集 RL 轨迹
.\.venv\Scripts\python.exe .\bot\admin_client.py run bot/run_bot.py `
  --settings bot/tuning.json --keybinds bot/keybinds.json --seconds 300 `
  --rl-policy E:\MapleStoryAutoBot-RL\models\bc\bc.pt --rl-mode balanced `
  --rl-record-dir E:\MapleStoryAutoBot-RL\datasets\rollouts\balanced\20261218_0410

# 统计、训练
.\.venv\Scripts\python.exe .\scripts\rl_report.py `
  E:\MapleStoryAutoBot-RL\datasets\rollouts\balanced\20261218_0410
.\.venv\Scripts\python.exe .\scripts\rl_train.py `
  --dataset E:\MapleStoryAutoBot-RL\datasets\rollouts\balanced\20261218_0410 `
  --model E:\MapleStoryAutoBot-RL\models\bc\bc.pt `
  --output E:\MapleStoryAutoBot-RL\models\balanced\balanced_001.pt --mode balanced
```

Tuning/keybind JSON should be copied to `config-backups/` at important checkpoints so a model's training conditions can be reconstructed.
