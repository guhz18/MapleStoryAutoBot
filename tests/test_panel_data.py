from tools import panel_data


def test_duration_formatting():
    assert panel_data.format_duration(None) == "—"
    assert panel_data.format_duration(45) == "45s"
    assert panel_data.format_duration(83) == "1m 23s"
    assert panel_data.format_duration(14342) == "3h 59m"


def test_state_and_floor_labels():
    assert panel_data.state_label("attack") == "战斗中"
    assert panel_data.state_label("unknown") == "unknown"
    assert panel_data.state_label("drop_down") == "下跳"
    assert panel_data.state_label("buff_defense") == "补防御"
    assert panel_data.state_label("loot_sweep") == "定时拾取"
    assert panel_data.state_label("accept_party") == "接受组队"
    assert panel_data.state_label("chat_reply") == "自动回复"
    assert panel_data.state_label("rl:normal_attack_hold") == "RL·普攻持续"
    assert panel_data.state_label("rl:group_attack_tap") == "RL·群攻单击"
    assert panel_data.state_label("rl:pickup") == "RL·拾取 Z"
    assert panel_data.state_label("rl:pickup_burst") == "RL·连续拾取"
    assert panel_data.floor_label("third") == "第三层"
    assert panel_data.floor_label("ground_right") == "右侧地面"
    assert panel_data.floor_label("ground_middle") == "中央地面"


def test_tail_log_file(tmp_path):
    path = tmp_path / "log.txt"
    path.write_text("\n".join(f"line {i}" for i in range(1, 11)) + "\n",
                    encoding="utf-8")
    assert panel_data.tail_log_file(path, max_lines=3) == [
        "line 8", "line 9", "line 10"]
    assert panel_data.tail_log_file(path, max_bytes=20, max_lines=5) == [
        "line 9", "line 10"]


def test_demo_snapshot_is_labelled_and_complete():
    snapshot = panel_data.demo_snapshot()
    assert snapshot["bridge"]["online"] is True
    assert [job["id"] for job in snapshot["jobs"]] == [8, 7, 6, 5, 4, 3, 2, 1]
    assert snapshot["jobs"][0]["running"] is True
    assert snapshot["live"]["state"] == "attack"
    assert len(snapshot["logs"]) >= 20
