from __future__ import annotations

from PIL import Image

from bot.rl.pickup_feedback import (
    PickupFeedback, is_pickup_message, normalize_message,
)


class FakeRecognizer:
    def __init__(self, outputs):
        self.outputs = list(outputs)
        self.crops = []

    def __call__(self, crop):
        self.crops.append(crop)
        if not self.outputs:
            return []
        return self.outputs.pop(0)


def test_pickup_message_normalization_and_filtering():
    assert normalize_message("获 取 物 品 （ 蓝 蘑 菇 盖 ）") == "获取物品（蓝蘑菇盖）"
    assert is_pickup_message("获 取 物 品 （ 蓝 蘑 菇 盖 ）")
    assert is_pickup_message("获 取 物 。 盖 ）")
    assert is_pickup_message("得到金币（+12）")
    assert not is_pickup_message("得到经验值（+24）")
    assert not is_pickup_message("")


def test_pickup_feedback_counts_new_visible_messages():
    fake = FakeRecognizer([
        ["得到经验值（+24）", "获取物品（蓝蘑菇盖）"],  # baseline
        ["得到经验值（+24）", "获取物品（蓝蘑菇盖）"],
        ["得到经验值（+24）", "获取物品（蓝蘑菇盖）", "获取金币（+12）"],
        ["获取物品（蓝蘑菇盖）", "获取物品（蓝蘑菇盖）"],
        ["获取物品（蓝蘑菇盖）"],
    ])
    feedback = PickupFeedback(recognizer=fake)
    frame = Image.new("RGB", (2049, 1152))

    assert feedback.observe(frame) == 0  # baseline
    assert feedback.observe(frame) == 0
    assert feedback.observe(frame) == 1
    assert feedback.observe(frame) == 1  # an extra identical line became visible
    assert feedback.observe(frame) == 0  # lines faded, not new pickups
    assert feedback.total == 2
    assert fake.crops[0].size == (449, 230)


def test_pickup_feedback_resets_baseline_and_survives_errors():
    logs = []
    calls = {"n": 0}

    def recognizer(_crop):
        calls["n"] += 1
        if calls["n"] == 1:
            return ["获取物品（a）"]
        if calls["n"] == 2:
            raise RuntimeError("ocr failure")
        return ["获取物品（a）", "获取物品（b）"]

    feedback = PickupFeedback(recognizer=recognizer, log=logs.append)
    frame = Image.new("RGB", (2049, 1152))
    assert feedback.observe(frame) == 0
    feedback.reset()
    assert feedback.observe(frame) == 0  # baseline after reset (also raises)
    assert feedback.disabled_reason == "RuntimeError: ocr failure"
    assert feedback.observe(frame) == 0
    assert any("pickup feedback OCR unavailable" in line for line in logs)
