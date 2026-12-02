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
