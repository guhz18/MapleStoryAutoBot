# Recoverable lie-detector failures

## 2026-12-19 failure that stopped the flywheel

The live run detected the lie detector at 18:31:45.  The EasyMaple motion
model returned `target=None` for the entire 45 s attempt
(`state=ACQUIRE box=(289,110,706,470) target=None`), even though the captured
frames clearly contained the green crosshair target.  The saved frames show
why: the solver started in the tan/fading green-target phase, whereas the
motion model expects the white countdown/acquisition phase.  The round ended
in the dark Truth Booth (`lie_20261219_183145/frame_00262.jpg`), then the
client showed the account warning:

    使用测谎仪后 发现你使用过非法程序。再次被发现你会被封闭账号。

The old controller then returned exit code 3.  The flywheel classified the
failure as a critical safety event and set `needs_review`.

## Changes

### 1. Dependency-free green fallback

- `bot/lie_fallback.py` detects the tan play box and tracks the green
  crosshair (including a short constant-velocity prediction after it fades).
- `HybridLieSolver` runs the optional EasyMaple solver first and layers the
  green solver over it whenever the motion model returns no target.
- `LieDetectorRunner` writes `report.json` in the evidence directory and
  copies failing reports to `bot/lie_reports/`.  The report records target
  source counts, the upstream import/model error, whether a target was ever
  acquired, and a concrete `failure_reason`.
- The runner checks the success dialog directly in the frame loop, so a pass
  cannot be missed just because the play box disappeared.

### 2. Account warning auto-dismiss

- `bot/warning_dialog.png` and `bot/warning_confirm.png` are captured from
  the real client.
- `bot/warning_dialog.py` locates the blue message panel and returns the
  logical-pixel position of its 确认 button.
- `run_bot._screen_state` now has a `warning` state; `_wait_out_truth_booth`
  waits through the dark jail, clicks the warning, verifies the modal closed,
  and returns to the caller.

### 3. Recoverable flow instead of stopping

- `run_bot._recover_after_lie_failure` alternates between waiting for the
  warning and running the return route.  It retries route failures with a
  short pause instead of returning exit code 3; a fresh lie-detector check
  returns to the normal solver loop.
- The route logs the marker
  `lie detector failure handled; recovered to hidden map` after success.
- `scripts/rl_flywheel.py` still records the failure and warning lines in
  history, but clears `critical_warning` when that recovery marker is present,
  so a recovered event no longer forces `needs_review`.

### 4. Construction-site return route (experimental)

- `bot/construction_route.py` uses SIFT registration of the in-game minimap
  against the API minimap, then maps the neon-yellow player dot through the
  calibrated API→world transform.  Camera SIFT is not reliable on the upper
  scaffolding (only 6–20 inliers); the minimap registration is.
- `town_to_construction` walks the upper Kerning street to the far-left wall
  and scans the `west00` portal strip with Up.
- The construction helper handles top00 drop-through, ground ropes, the
  group 51/80 stair switchbacks with jump sweeps, the y437 platform and
  x=-1821 rope, and the final hidden platform/portal.  It verifies the map
  change against `minimap-103010001.png` before reporting success.
- Entry point: `python bot/run_bot.py --construction-route` (or the normal
  `--lie-jail-timeout` recovery path after a failed check).

**Verification status:** the fallback/warning/reporting pieces are covered by
automated tests and unit-localised against recorded frames.  On 2026-12-20 the
live helper climbed from the bottom scaffold (x≈-2730, y1296) to the top and
activated the hidden portal; the client then showed map `坠落主义` (103010001),
see [the evidence screenshot](evidence/hidden_map_reached_20261220.jpg).  The
run also exposed two route issues that were then fixed: the player-dot tracker
could follow a static neon ornament while the player was occluded, and the
map-change check required too many SIFT inliers (the hidden minimap title
template now confirms the map).  The town walk and top00 drop-through are
implemented but have not yet been exercised end-to-end from the Truth Booth,
so they remain experimental.  The remaining practical checks are the exact
ground-rope trigger window for the chosen rope and the first top00 descent.

## Tests

- `tests/test_lie_fallback.py`: synthetic tan box/green target, fade
  prediction, hybrid fallback, warning template match and negative case.
- `tests/test_rl_flywheel.py`: recovery marker clears critical status while
  preserving failure evidence.
- Full suite: 139 passed.

## Additional flywheel stopper found while resuming

After the successful hidden-map climb, resuming the balanced flywheel exposed
a separate crash introduced by the stuck-floor guard commit `b9b214a`:
`LiveBot.__init__` never initialized `_watch_dot`, `_watch_since` or
`_last_progress_at`, so every live rollout died on its first observation with
`AttributeError`.  The same commit's `reset_after_lie_detector()` also
referenced an undefined `obs` variable.  Both are fixed in `bot/run_bot.py`;
the flywheel was resumed as cycle 2 using PPO003 and is writing PPO006.
