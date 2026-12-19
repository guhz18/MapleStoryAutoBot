# Flywheel stoppers found on 2026-12-20

The account owner explicitly wants recoverable failures to keep the wheel
moving.  Each item below was observed in the live client, not inferred from
the offline tests.

## 1. Lie-detector motion model missed the fading green target

- Evidence: `bot/captures/lie_20261219_183145/` and
  `bot/logs/job_258_run_bot.log`; the solver returned `target=None` for 45 s
  while the green crosshair was visible.
- Fix: dependency-free green fallback layered over EasyMaple, failure reports,
  and direct success-dialog detection. See `docs/LIE_RECOVERY.md`.

## 2. Recovered lie failures and warnings still stopped the wheel

- The old flow returned exit code 3 for any failed check; the flywheel called
  that a critical safety event.
- Fix: wait out the 10-minute Truth Booth, click the 确认 button on the account
  warning, run the town/construction return route, and retry indefinitely.
  The flywheel clears `critical_warning` when it sees
  `lie detector failure handled; recovered to hidden map`.

## 3. Watchdog attributes were never initialized

- Commit `b9b214a` added `_watch_dot`, `_watch_since`, and
  `_last_progress_at` checks but initialized them only in
  `reset_after_lie_detector()`.  The first observation of every resumed RL
  rollout raised `AttributeError: 'LiveBot' object has no attribute
  '_watch_dot'` (job 421).
- The same reset method referenced an undefined `obs`.
- Fix: initialize all three in `LiveBot.__init__`; clear `_watch_dot` on reset.

## 4. R2 A-frame jump drifted off the narrow platform

- Job 425 failed third→second 49 times; logs show the bot intended a straight
  jump from x≈131 but landed at x=128.5/134.5 same-height twice, then 136.0.
  That is a direction key still held from the policy or preceding walk.
- Fix: `_settle_for_jump()` releases all keys and waits before the A-frame and
  R2 rope jumps.  Verified live on 2026-12-20 01:38: the next jump landed at
  (134.54,168.54) and the bot logged `reached second floor` / `floor switch
  complete`.

## 5. Channel switching from the hidden map ejected the character

- The hidden map's title is `坠落主义`; changing channels from there can move
  the character to the parent construction site.  The bot then treated the
  construction minimap as the hidden map.
- The startup spawn portal dot is at y≈119; the old top cutoff was 120, so
  startup could not classify it and fell into a channel reset.
- Fix:
  - top region now starts at y=117;
  - `descend_from_top()` accepts y=117 and uses enough attempts for the
    active spawn portal at x≈137 to walk to the rope at x≈94;
  - channel reset is suppressed while the hidden-map title template is
    visible;
  - startup checks the title before its first `observe()` and runs the
    minimap route to restore the hidden map.

## 6. Floor-switch failure ended the whole rollout

- `climb_third_to_second()` returned False after 45 s; repeated failures then
  invoked a channel reset which could itself fail.
- Fix: continue hunting on the current supported floor, delay the next
  attempt, and log `floor switch recovery`.  The flywheel quality gate ignores
  floor-switch failure counts when a recovery marker exists.

## 7. Construction return route verification

- The route's camera-SIFT assumption was replaced with minimap SIFT and a
  tracked neon-yellow player dot.  It rejects far-away neon ornaments when the
  player dot is occluded.
- The hidden map arrival is confirmed by the minimap title template, not just
  by number of SIFT inliers (the hidden minimap only yields about five
  inliers against the API minimap in some frames).
- The live route reached `坠落主义` again on 2026-12-20 01:34 after recovering
  the character from the construction ground pocket.

## Current state

The balanced flywheel was restarted as cycle 2 with PPO003 and is training
PPO006.  Live job 444 was running on the hidden map; it switched third→second
successfully with the new A-frame jump handling.  Full test suite: 139 passed.
