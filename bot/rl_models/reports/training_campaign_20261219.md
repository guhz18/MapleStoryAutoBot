# RL training campaign — 2026-12-19

This is an in-progress campaign, not a final acceptance report. All artifacts stay under the
project (`bot/rl_data`, `bot/rl_models`); the E: drive was not used. The account-risk
warning from 2026-12-18 remains; the user explicitly instructed continuing anyway.

## Data and warm start

- New expert recording on 103010001, legacy controller, 30 min:
  `bot/rl_data/datasets/expert/20261219_0310_legacy` — 3,906 recorded, 293 skipped.
- Combined expert data: 10,409 examples. New BC:
  `bot/rl_models/models/bc/bc_pickup_20261219_0340.pt` — 80 epochs, 9,368 train /
  1,041 val, best validation accuracy 0.8377 (best state restored).
- Legacy 30 min baseline at level 36 (`job_196`, log `bot/logs/job_196_run_bot.log`):
  EXP +8.03 percentage points (0.271 %/min), 13 EXP-progress events, gross HP loss 137
  (4.62/min), 299 pickup bursts, longest no-progress gap 175 s. Values are parsed from
  the legacy action log because legacy has no RL reward tracker.

## Balanced PPO

All three balanced rollouts were 30 minutes at level 36.

| Run | model | transitions | EXP progress | EXP/min | HP lost | HP/min | progress events | pickups / attempts | occlusion pickup attempts |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `20261219_0345_bc_new` | new BC | 3,633 | 8.03 | 0.268 | 188 | 6.27 | 14 | 538 / 255 | 1 |
| `20261219_0415_ppo002` | balanced_002 | 3,545 | 8.43 | 0.281 | 107 | 3.57 | 14 | 483 / 295 | 2 |
| `20261219_0445_ppo003` | balanced_003 | 3,661 | 8.43 | 0.281 | 128 | 4.27 | 14 | 593 / 291 | 6 |

- Two PPO updates, 40 epochs each: 002 from the expanded BC on the BC rollout; 003 from
  002 on the 002 rollout. Reports are next to the checkpoints.
- `balanced_pickup_002.pt` is the better balanced candidate so far: it matches the
  legacy EXP rate while reducing gross HP loss and preserving model-owned pickup.

## Mode fine-tuning (level 37)

The character reached level 37 at about 05:27, so the mode runs below are at level 37.
A fresh level-37 legacy baseline has not yet been run.

- Dodge data: `20261219_0520_base` (interrupted by a solved lie detector at 05:28;
  1,453 transitions) + `20261219_0535_cont` (3,725; combined
  5,178 transitions). `dodge_pickup_001.pt` trained 40 epochs from balanced_002.
  Final 30 min evaluation: 3,815 transitions, 12 progress events, EXP +7.23
  (0.241/min), HP loss 84 (2.80/min), 418 / 247 pickups/attempts, 3 occlusion
  pickup attempts. The pre-PPO dodge-reward rollout at level 37 had HP loss 135 and
  EXP +8.03 over the same 30 min; PPO sharply reduced HP loss at an EXP cost.
- Berserk data: `20261219_0640_base` — 4,230 transitions, 12 progress events, HP loss
  81, EXP +7.23. `berserk_pickup_001.pt` trained 40 epochs from balanced_002.
  Evaluation `20261219_0710_eval` ended after 27.4 min because the character left the
  supported floors (ground pipe at the lower-right of 坠落主义): 3,902 transitions,
  11 progress events, EXP +6.43 (0.234/min), HP loss 85 (3.10/min), 135 / 136
  pickups/attempts. The safety layer stopped cleanly, but the legacy ground-recovery
  loop could not return the character to the supported floors.

## Safety events

- 2026-12-19 04:17: lie detector detected during the PPO 002 evaluation; solver passed.
- 05:28: lie detector detected during dodge data collection; solver passed, post-lie
  screen was initially ambiguous so automation paused; restarted manually.
- 06:21: lie detector detected during dodge evaluation; solver passed and returned the
  bot to normal play automatically.
- No new account warning and no ban were observed. The 2026-12-18 warning remains.

## Current blocker

The character is at the 坠落主义 lower-right ground (near the large pipe), level 37,
after the berserk evaluation. The old controller's ground recovery repeatedly logs
`ground-right ... walking to step and hopping` without moving. Manual left/jump, Up,
channel changes, and the world map did not move it from that pocket. No bot is running.
The inventory contains Nautilus Return Scrolls (诺特勒斯回城卷); using one (or a relog)
would free the character. A manual move back to a huntable floor (ideally the same map)
is required before further live rollouts.

## Not yet done

- Fresh level-37 legacy baseline and balanced-002 evaluation at the same level.
- A completed level-37 berserk evaluation (currently stopped by the off-floor condition).
- Prevent/robustly recover RL off-floor falls (particularly on other maps) before
  long training resumes.
- Map-general validation; this campaign is still for 坠落主义 only.
