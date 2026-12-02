from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from config import LabConfig, load_config
from memory_store import (
    CompactMemoryManager,
    MemoryDecayManager,
    UserProfileStore,
    estimate_tokens,
    extract_profile_updates,
    extract_profile_updates_with_confidence,
)
from model_provider import build_chat_model, message_text


@dataclass
class AgentContext:
    user_id: str
    memory_path: str


class AdvancedAgent:
    """TODO CP3: implement Agent B / Advanced Agent.

    Required memory layers:
    1. within-session memory
    2. persistent `User.md`
    3. compact memory for long threads
    """

    def __init__(self, config: LabConfig | None = None, force_offline: bool = False) -> None:
        self.config = config or load_config()
        self.force_offline = force_offline
        self.profile_store = UserProfileStore(self.config.state_dir / "profiles")
        self.compact_memory = CompactMemoryManager(
            threshold_tokens=self.config.compact_threshold_tokens,
            keep_messages=self.config.compact_keep_messages,
        )
        self.thread_tokens: dict[str, int] = {}
        self.thread_prompt_tokens: dict[str, int] = {}
        import os
        decay_days = int(os.getenv("MEMORY_DECAY_DAYS", "180"))
        decay_min_access = int(os.getenv("MEMORY_DECAY_MIN_ACCESS", "1"))
        self.decay_manager = MemoryDecayManager(
            metadata_path=self.config.state_dir / "profile_metadata.json",
            decay_days=decay_days,
            min_access_count=decay_min_access,
        )

        # (Tuỳ chọn, bonus) bật live mode khi config cho phép, ví dụ:
        # if not force_offline and self.config.live_mode:
        #     self.langchain_agent = self._maybe_build_langchain_agent()
        self.langchain_agent = self._maybe_build_langchain_agent() if (
            not force_offline and self.config.live_mode
        ) else None

    def reply(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        if self.langchain_agent is not None:
            return self._reply_live(user_id, thread_id, message)
        return self._reply_offline(user_id, thread_id, message)

    def token_usage(self, thread_id: str) -> int:
        return self.thread_tokens.get(thread_id, 0)

    def prompt_token_usage(self, thread_id: str) -> int:
        return self.thread_prompt_tokens.get(thread_id, 0)

    def memory_file_size(self, user_id: str) -> int:
        return self.profile_store.file_size(user_id)

    def compaction_count(self, thread_id: str) -> int:
        total = 0
        suffix = "\x00" + thread_id
        for key in self.compact_memory.state:
            if key == thread_id or key.endswith(suffix):
                total += self.compact_memory.compaction_count(key)
        return total

    def _reply_offline(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        confident_updates = extract_profile_updates_with_confidence(message)
        updates = {
            key: value
            for key, (value, confidence) in confident_updates.items()
            if confidence >= self.config.confidence_threshold
        }
        if updates:
            self._upsert_profile(user_id, updates)
            self.decay_manager.touch(user_id, updates)

        memory_key = f"{user_id}\x00{thread_id}"
        self.compact_memory.append(memory_key, "user", message)
        prompt_tokens = self._estimate_prompt_context_tokens(user_id, thread_id)
        response = self._offline_response(user_id, thread_id, message)
        self.compact_memory.append(memory_key, "assistant", response)

        self.thread_tokens[thread_id] = self.thread_tokens.get(thread_id, 0) + estimate_tokens(message) + estimate_tokens(response)
        self.thread_prompt_tokens[thread_id] = self.thread_prompt_tokens.get(thread_id, 0) + prompt_tokens
        return {"response": response, "prompt_tokens": prompt_tokens, "mode": "offline"}

    def _estimate_prompt_context_tokens(self, user_id: str, thread_id: str) -> int:
        profile = self.profile_store.read_text(user_id)
        context = self.compact_memory.context(f"{user_id}\x00{thread_id}")
        recent = " ".join(str(item["content"]) for item in context["messages"])
        return estimate_tokens(profile) + estimate_tokens(str(context["summary"])) + estimate_tokens(recent)

    def _offline_response(self, user_id: str, thread_id: str, message: str) -> str:
        self._apply_decay(user_id)
        profile = self.profile_store.read_text(user_id)
        facts: dict[str, str] = {}
        for line in profile.splitlines():
            line = line.strip()
            if line.startswith("- ") and ":" in line:
                key, value = line[2:].split(":", 1)
                facts[key.strip()] = value.strip()
        if facts:
            self.decay_manager.touch(user_id, facts)

        low = message.casefold()
        is_question = "?" in message or any(word in low for word in (
            "nhắc", "tên", "ở đâu", "nơi ở", "nghề", "đồ uống", "món ăn", "nuôi", "style", "trả lời",
        ))
        if not is_question:
            return "Đã ghi nhận."

        requested: list[str] = []
        if "tên" in low and facts.get("name"):
            requested.append(f"Tên: {facts['name']}")
        if ("ở đâu" in low or "nơi" in low or "sống" in low or "địa" in low or "huế" in low) and facts.get("location"):
            requested.append(f"Nơi ở hiện tại: {facts['location']}")
        if "nghề" in low and facts.get("profession"):
            requested.append(f"Nghề nghiệp: {facts['profession']}")
        if "đồ uống" in low and facts.get("favorite_drink"):
            requested.append(f"Đồ uống yêu thích: {facts['favorite_drink']}")
        if "món ăn" in low and facts.get("favorite_food"):
            requested.append(f"Món ăn yêu thích: {facts['favorite_food']}")
        if ("nuôi" in low or "con gì" in low) and facts.get("pet"):
            requested.append(f"Thú cưng: {facts['pet']}")
        if ("style" in low or "trả lời" in low) and facts.get("response_style"):
            requested.append(f"Style: {facts['response_style']}")
        if ("quan tâm" in low or "mối quan tâm" in low or "python" in low or "ai" in low) and facts.get("interests"):
            requested.append(f"Mối quan tâm: {facts['interests']}")

        if requested:
            return "; ".join(requested) + "."
        return "Mình chưa lưu thông tin đó trong hồ sơ."

    def _upsert_profile(self, user_id: str, updates: dict[str, str]) -> None:
        self._apply_decay(user_id)
        profile = self.profile_store.read_text(user_id)
        lines = [line for line in profile.splitlines() if line.strip() and line != "# User Profile"]
        facts: dict[str, str] = {}
        for line in lines:
            line = line.strip()
            if line.startswith("- ") and ":" in line:
                key, value = line[2:].split(":", 1)
                facts[key.strip()] = value.strip()
        facts.update(updates)
        if not facts:
            return
        output = ["# User Profile"]
        for key in ("name", "location", "profession", "response_style", "interests", "favorite_drink", "favorite_food", "pet"):
            if key in facts:
                output.append(f"- {key}: {facts[key]}")
        self.profile_store.write_text(user_id, "\n".join(output) + "\n")

    def _apply_decay(self, user_id: str) -> None:
        expired = self.decay_manager.expired_keys(user_id)
        if not expired:
            return
        profile = self.profile_store.read_text(user_id)
        facts: dict[str, str] = {}
        for line in profile.splitlines():
            line = line.strip()
            if line.startswith("- ") and ":" in line:
                key, value = line[2:].split(":", 1)
                facts[key.strip()] = value.strip()
        for key in expired:
            facts.pop(key, None)
        output = ["# User Profile"]
        for key in ("name", "location", "profession", "response_style", "interests", "favorite_drink", "favorite_food", "pet"):
            if key in facts:
                output.append(f"- {key}: {facts[key]}")
        self.profile_store.write_text(user_id, "\n".join(output) + "\n")

    def _reply_live(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        updates = extract_profile_updates_with_confidence(message)
        filtered = {
            key: value
            for key, (value, confidence) in updates.items()
            if confidence >= self.config.confidence_threshold
        }
        if filtered:
            self._upsert_profile(user_id, filtered)
            self.decay_manager.touch(user_id, filtered)

        profile = self.profile_store.read_text(user_id)
        context = self.compact_memory.context(f"{user_id}\x00{thread_id}")
        prompt = (
            "Bạn là trợ lý offline/live. Dùng hồ sơ và ngữ cảnh sau. "
            "Ưu tiên fact mới nhất, bỏ fact bị đính chính.\n"
            f"Hồ sơ:\n{profile}\n"
            f"Tóm tắt:\n{context['summary']}\n"
            f"Nội dung người dùng: {message}"
        )
        result = self.langchain_agent.invoke(prompt)
        response = message_text(result)
        memory_key = f"{user_id}\x00{thread_id}"
        self.compact_memory.append(memory_key, "user", message)
        self.compact_memory.append(memory_key, "assistant", response)
        prompt_tokens = estimate_tokens(prompt)
        self.thread_tokens[thread_id] = self.thread_tokens.get(thread_id, 0) + estimate_tokens(message) + estimate_tokens(response)
        self.thread_prompt_tokens[thread_id] = self.thread_prompt_tokens.get(thread_id, 0) + prompt_tokens
        return {"response": response, "prompt_tokens": prompt_tokens, "mode": "live"}

    def _maybe_build_langchain_agent(self):
        """TUỲ CHỌN (bonus live mode) — bỏ qua được nếu chỉ làm offline.

        Wire a live agent with tools and compact middleware.

        High-level design:
        - `build_chat_model(self.config.model)` for the selected provider
        - `InMemorySaver` for short-term thread state
        - tool to read `User.md`
        - tool to write/edit `User.md`
        - dynamic prompt that injects profile memory
        - summarization middleware for long threads
        """

        return build_chat_model(self.config.model)
