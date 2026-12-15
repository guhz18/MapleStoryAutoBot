# Changelog

## 0.1.0 - 2026-12-16

Initial public source preview. Windows-only; requires a user-supplied
nameplate template; optional EasyMaple checkout is not included.

### Added

- Screen-driven controller for the tested `金银岛 / 堕落主义` route: HUD,
  minimap, nameplate, coloured monster detection, decision policy, combat,
  potions, sitting and recovery.
- Held X/C skills, minimum hold time, Ctrl fallback, and randomized timing.
- Automatic pickup in safe approach/patrol windows with a six-tap short Z
  burst and configurable interval.
- Humanisation: randomized floor dwell/empty switch timing, short safe
  pauses, occasional cursor fidgets.
- Lie-detector preparation detection, optional motion-solver auto-response,
  success-dialog detection and confirmation click, evidence capture and
  fail-safe stop.
- Localhost-only elevated job bridge with authenticated RPC and a narrow
  script allow-list; setup/start helper scripts.
- Windows one-click launcher (`StartBot.cmd` + `scripts/oneclick.ps1`) with
  first-run setup, nameplate capture, preflight checks, duplicate-job guard
  and UAC bridge startup.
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
- Auto pickup is blind to item types and only collects nearby drops; no
  automatic restocking, top-floor ascent, or other anti-bot test variants.
- A repository-wide license has not been selected yet.
