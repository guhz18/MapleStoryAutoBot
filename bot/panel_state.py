"""Names shared between the bot and the operator control panel."""

# The panel holds this mutex for its lifetime, both to enforce a single
# instance and to tell the bot that the operator is managing the session.
# While it exists, bot.winio.GameIO.capture_checked() will not steal the
# foreground back from the panel; closing the panel releases it.
PANEL_MUTEX_NAME = "Local\\MapleAuto.ControlRoom"
