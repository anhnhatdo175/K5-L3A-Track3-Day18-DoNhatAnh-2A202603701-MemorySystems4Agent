from __future__ import annotations

from pathlib import Path

from agent_advanced import AdvancedAgent
from agent_baseline import BaselineAgent
from config import load_config
from dataclasses import replace
from memory_store import CompactMemoryManager, UserProfileStore


def make_config(tmp_path: Path):
    config = load_config(tmp_path)
    return replace(
        config,
        state_dir=tmp_path / "state",
        compact_threshold_tokens=80,
        compact_keep_messages=2,
    )


def test_user_markdown_read_write_edit(tmp_path: Path) -> None:
    store = UserProfileStore(tmp_path / "profiles")
    path = store.write_text("student", "Huế và Huế")
    assert path == store.path_for("student")
    assert store.edit_text("student", "Huế", "Đà Lạt") is True
    assert store.read_text("student") == "Đà Lạt và Huế"
    assert store.edit_text("student", "không tồn tại", "x") is False
    assert store.file_size("student") > 0


def test_compact_trigger(tmp_path: Path) -> None:
    manager = CompactMemoryManager(threshold_tokens=80, keep_messages=2)
    manager.append("thread", "user", "Mình tên là An.")
    for index in range(8):
        manager.append("thread", "user", ("Bối cảnh dài để kiểm tra compact. " * 12) + str(index))
    context = manager.context("thread")
    assert manager.compaction_count("thread") >= 1
    assert len(context["messages"]) == 2
    assert context["messages"][-1]["content"].endswith("7")
    assert "an" in str(context["summary"]).casefold()


def test_cross_session_recall(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    baseline = BaselineAgent(config, force_offline=True)
    advanced = AdvancedAgent(config, force_offline=True)
    baseline.reply("user", "old", "Mình tên là Lan Anh.")
    advanced.reply("user", "old", "Mình tên là Lan Anh.")
    assert "lan anh" in baseline.reply("user", "old", "Mình tên gì?")["response"].casefold()
    assert "lan anh" not in baseline.reply("user", "new", "Mình tên gì?")["response"].casefold()
    restarted = AdvancedAgent(config, force_offline=True)
    assert "lan anh" in restarted.reply("user", "new", "Mình tên gì?")["response"].casefold()


def test_compact_reduces_prompt_load_on_long_thread(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    baseline = BaselineAgent(config, force_offline=True)
    advanced = AdvancedAgent(config, force_offline=True)
    for index in range(36):
        text = ("Ngữ cảnh kỹ thuật rất dài để stress compact memory. " * 10) + str(index)
        baseline.reply("reader", "long", text)
        advanced.reply("reader", "long", text)
    assert advanced.compaction_count("long") > 0
    assert 0 < advanced.prompt_token_usage("long") < baseline.prompt_token_usage("long")


def test_confidence_threshold_filters_profile_updates(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    high = replace(config, confidence_threshold=0.95)
    agent = AdvancedAgent(high, force_offline=True)
    agent.reply("user", "one", "Mình đang ở Huế.")
    assert "Huế" not in agent.profile_store.read_text("user")

    low = replace(config, confidence_threshold=0.70)
    agent = AdvancedAgent(low, force_offline=True)
    agent.reply("user", "one", "Mình đang ở Huế.")
    assert "Huế" in agent.profile_store.read_text("user")


def test_profile_decay_explicit_and_frequency_controlled(tmp_path: Path) -> None:
    import json
    import time

    config = make_config(tmp_path)
    agent = AdvancedAgent(config, force_offline=True)
    agent.profile_store.write_text(
        "decay-user",
        "# User Profile\n- interests: temp-interest\n",
    )
    agent.decay_manager.decay_days = 30
    agent.decay_manager.min_access_count = 2
    agent.decay_manager.metadata_path.write_text(
        json.dumps({
            "decay-user": {
                "interests": {
                    "access_count": 1,
                    "last_access": time.time() - 31 * 86400,
                }
            }
        }),
        encoding="utf-8",
    )
    agent._apply_decay("decay-user")
    assert "temp-interest" not in agent.profile_store.read_text("decay-user")


def test_live_mode_routes_to_provider_without_affecting_offline_default(tmp_path: Path, monkeypatch) -> None:
    import agent_advanced

    class FakeResult:
        content = "Phản hồi live kiểm thử"

    class FakeModel:
        def invoke(self, prompt):
            assert isinstance(prompt, str)
            return FakeResult()

    monkeypatch.setattr(agent_advanced, "build_chat_model", lambda provider: FakeModel())
    config = make_config(tmp_path)
    config = replace(config, live_mode=True)
    agent = AdvancedAgent(config, force_offline=False)
    result = agent.reply("live-user", "live-thread", "Xin chào")
    assert result["mode"] == "live"
    assert "live" in result["response"].casefold()
