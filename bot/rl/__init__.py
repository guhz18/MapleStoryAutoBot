"""Optional local-vision reinforcement-learning combat package.

The package is deliberately independent from the legacy controller.  Import
it lazily from ``bot/run_bot.py`` only when the RL mode is enabled so the
existing automation keeps working without PyTorch installed.
"""
