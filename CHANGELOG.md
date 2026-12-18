# Changelog

## Unreleased

### Added

- RL policy action space: movement (`left/right/up/down/jump`), three attack
  categories (normal/strong/group, each with hold and tap variants), and
  pickup (`pickup` single Z, `pickup_burst` repeated Z). Potions, sitting,
  drop, lie-detector handling and all buffs remain safety/supervisor work;
  pickup is a policy output, and the legacy pickup heuristics/sweeps/Z-tap
  traversal helpers are disabled whenever an RL policy is active.
- Multi-buff scheduler with independent per-buff keys and periods, plus a
  control-room “键位设置” dialog for every combat/safety output key
  (movement, jump, attacks, HP/MP potions, pickup, sit and multiple buffs).
  Bindings persist in an ignored `bot/keybinds.json`; the controller reloads
  them live and releases old held keys before switching. The old numeric
  `defense_buff_interval` tuning field/CLI flag is retired in favor of the
  buff list.
- Explicit RL combat-mode safety: entering dry-potion bottom rest or the lie
  detector ends the RL episode and releases keys; ordinary HP/MP potions
  release the RL keys for the potion step and continue the same episode when
  no transition is pending. Buffs are scheduled independently and do not end
  the episode. The last known player center is reused briefly when the
  nameplate is occluded, so the policy can keep acting during damage-number
  or monster occlusion instead of the legacy wait.
- Added the key-binding/safety tests and archived the pre-redesign datasets
  and models. Updated the RL documentation for the combat-only action space.
- Redirected controller stdout/stderr now use UTF-8 so Chinese buff names and
  safety messages survive the admin bridge's UTF-8 log reader.
- Optional RL controller assist to face the nearest in-range target before
  attack actions (group attacks pick the side with more targets); enabled by
  default for RL, disable with `--no-rl-auto-face`.
- Pickup reward/statistics from the game's item/coin system messages via the
  Windows OCR bridge. The OCR never selects or blocks an action; it only
  increments pickup reward. `pickup_bonus` and an occlusion-pickup shaping
  term were added, and behavior cloning can seed single-Z labels from a
  fraction of legacy burst-pickup demonstrations.
- Expert migration now preserves legacy pickup labels as `pickup_burst`, and
  the RL recorder creates missing output directories. Long live rollouts use
  an 8192-step chunk instead of truncating GAE at every 512-step file, and
  `--ui-click` / `--ui-tap` provide an elevated, one-shot admin helper for
  dismissing an observed modal dialog.

### Changed

- Existing tuning and local-combat behavior remain the default when RL is
  disabled; the legacy defense-buff schedule is preserved by the default
  buff row (`1` every 240 seconds).
- Small RL datasets, models, reports and configuration backups now live under
  the ignored project directories `bot/rl_data` and `bot/rl_models`; only
  genuinely GB-scale datasets should be moved to an external drive.
- After a 30-minute audit showed the no-kill shaping accounted for almost all
  reward and produced PPO value loss 448, its rate/accel coefficients were
  scaled to 1/20 across all modes; the same-sized follow-up rollout produced
  value loss 1.93 while retaining anti-kite pressure.

## 0.1.0 - 2026-12-16

Initial public source preview. Windows-only; requires a user-supplied
nameplate template; optional EasyMaple checkout is not included.

### Added

- Screen-driven controller for the tested `金银岛 / 堕落主义` route: HUD,
  minimap, nameplate, coloured monster detection, decision policy, combat,
  potions, sitting and recovery.
- Dry-potion survival now drops through platforms with Down+Alt to the
  monster-free bottom floor and stays seated until both HP and MP reach 100%.
  It no longer interrupts the rest with periodic potion probes or a fixed
  retry timer; potion attempts are re-enabled after the full rest. The old
  HP-probe interval setting and CLI flag were removed.
- Second-to-third floor switching now uses the Down+Alt drop at the current
  position instead of walking to the left edge of the second floor.
- Added a timed defense-buff refresh: while hunting, presses hotkey `1` every
  240 seconds by default (4-minute buff, adjustable in the panel) to reduce HP
  potion use.
- Fixed a policy `KeyError` when the dry-potion critical-HP attack candidate
  was selected, and added the control-room label for `ground_middle`.
- Held X/C skills, minimum hold time, Ctrl fallback, and randomized timing.
- Automatic pickup in safe approach/patrol windows with a six-tap short Z
  burst and configurable interval.
- Added a periodic pickup pulse (default every 60 seconds) that sends longer Z
  bursts and a vertical jump, plus Z bursts when the route stands on the
  warning A-frame; the interval is configurable. Drop-lifetime research is
  documented in `docs/DROP_TIMING.md`.
- The periodic pickup now performs a centered sweep of the current
  second/third-floor platform: it walks the safe middle span while tapping Z,
  periodically jumps, pauses to pick on yellow/black warning-barrier tops,
  and defers a due floor switch until the sweep is done. The older
  opportunistic pass-by pickup remains enabled.
- Fixed the bottom-to-third-floor rope alignment: the recovery controller now
  homes in on the minimap x=109 rope position with short correction taps
  instead of jumping repeatedly at x=107.54.
- Added a configurable centered platform-scan percentage for the timed loot
  sweep (default 80%, leaving 10% safety margins at both ends) so knockback
  cannot push the character off the platform edge during pickup.
- Added append-only UTF-8 text logs that are never auto-pruned:
  `bot/logs/chat_history.log` records every actual DeepSeek API chat request
  (local time, speaker, message, reply or error) plus successful send events,
  and `bot/logs/party_accepts.log` records every auto-accepted invitation
  with its time, cumulative count and click position. The party count resumes
  from the log after a restart.
- Periodic screenshots are off by default; captures are event-driven (start,
  level-up, floor-switch failure, recovery/descent failure, lie detector).
  The capture interval is configurable, and `bot/captures` images are pruned
  oldest-first when their total size exceeds a configurable cap (default
  256 MB, newest image retained).
- Shared live-tuning module (`bot/tuning.py`) and a control-panel “阈值设置”
  dialog: HP/MP potion thresholds now default to 50% / 0%; defense-buff,
  periodic-pickup, floor dwell, empty-floor switch and pickup intervals are
  editable. Values are saved atomically to the ignored
  `bot/tuning.json` and reloaded by controllers started with `--settings`.
- Optional nearby-chat assistant: a new “聊天设置” dialog stores a DeepSeek API
  key locally (ignored `bot/chat_settings.json`), reads the game's normal
  bottom chat bar with RapidOCR, and asks DeepSeek for a very short Chinese
  reply (hard 100-character cap, 64 output tokens, no chat history). Replies
  are typed via Enter + Unicode SendInput + Enter with API rate limits and no
  retry on errors.
- Automatic party-invite confirmation using Windows OCR: when OCR sees an
  invite prompt containing “邀请” plus a party/team term and a nearby
  “确定/确认/接受/同意/是” button, the controller clicks it. It ignores
  bare “join” prompts that name family/guild/friend/trade targets, and
  requires a second cancel-style button for matches inside the chat bar.
- Added the chat/party runtime dependencies (`rapidocr-onnxruntime`,
  `onnxruntime`, and the Windows Runtime Python OCR projection) to
  `requirements.txt`; the setup scripts install them, and the environment
  checker reports missing OCR support.
- Humanisation: randomized floor dwell/empty switch timing, short safe
  pauses, occasional cursor fidgets.
- Lie-detector preparation detection, optional motion-solver auto-response,
  success-dialog detection and confirmation click, evidence capture and
  fail-safe stop.
- Localhost-only elevated job bridge with authenticated RPC and a narrow
  script allow-list; setup/start helper scripts.
- Windows launcher hierarchy: `StartBot.cmd` opens the Night Orchard control
  panel; `scripts/oneclick.ps1` remains available for terminal-only direct
  start. Both handle first-run setup, preflight checks, duplicate-job guard
  and UAC bridge startup.
- Night Orchard Tkinter control-room panel: start/stop/force-stop actions,
  bridge/game/solver/nameplate link status, live telemetry, task history with
  log selection, colour-coded log stream, environment self-check, nameplate
  capture, one-instance focus handling, UAC-aware start, and automatic return
  to the game after a successful start.
- Panel data helpers, Windows DPI/dark-titlebar integration, an original
  vector-style application icon, and a synthetic `--demo` preview mode.
- Shared session mutex between the panel and bot: while the control panel is
  open, a current-version bot no longer steals the foreground back from the
  operator; closing the panel restores normal focus recovery.
- Panel preview image generated from synthetic demo data in the README.
- Setup scripts, nameplate cropping tool, environment checker, release
  archive builder, public offline tests and CI workflow.
- Documentation for features, setup, supported boundaries, trigger research
  and third-party notices.

### Known limitations

- Not a general-purpose bot: one game/client layout, map, character setup and
  key mapping were tested.
- Reference-game automation may violate the game's Terms of Service and lead
  to account penalties; no detection-avoidance guarantee is provided.
- EasyMaple has no root LICENSE at the time of writing and is not bundled.
- Pickup is still detection-free: the timed sweep covers the current
  second/third-floor platform, not every floor, and barrier drops require the
  character to pass/jump within pickup range; no full-map item navigation,
  automatic restocking, top-floor ascent, or other anti-bot test variants.
- Chat/party automation is opt-in via `--chat-settings` and depends on OCR
  language support plus the user's DeepSeek account. It only reads the normal
  bottom chat bar (not overhead bubbles, whispers, or party chat formats) and
  does not switch chat channels; the party OCR path was not live-tested
  against a real invitation popup.
- A repository-wide license has not been selected yet.
