from types import SimpleNamespace

import pytest

from bot.run_bot import LiveBot


def test_livebot_missing_nameplate_fails_fast(tmp_path):
    args = SimpleNamespace(
        nameplate=str(tmp_path / "missing-nameplate.png"),
        lie_popup_template=str(tmp_path / "missing-popup.png"),
    )
    with pytest.raises(FileNotFoundError, match="nameplate"):
        LiveBot(args)
