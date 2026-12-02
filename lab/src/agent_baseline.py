from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from config import LabConfig, load_config
from memory_store import estimate_tokens
from model_provider import build_chat_model, message_text


@dataclass
class SessionState:
    messages: list[dict[str, str]] = field(default_factory=list)
    token_usage: int = 0
    prompt_tokens_processed: int = 0


class BaselineAgent:
    """TODO CP2: implement Agent A.

    Requirements:
    - Within-session memory only
    - No persistent `User.md`
    - Should forget long-term facts across new threads
    """

    def __init__(self, config: LabConfig | None = None, force_offline: bool = False) -> None:
        self.config = config or load_config()
        self.force_offline = force_offline
        self.sessions: dict[str, SessionState] = {}

        self.langchain_agent = self._maybe_build_langchain_agent() if (
            not force_offline and self.config.live_mode
        ) else None

    def reply(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        if self.langchain_agent is not None:
            return self._reply_live(thread_id, message)
        return self._reply_offline(thread_id, message)

    def token_usage(self, thread_id: str) -> int:
        return self.sessions[thread_id].token_usage if thread_id in self.sessions else 0

    def prompt_token_usage(self, thread_id: str) -> int:
        return self.sessions[thread_id].prompt_tokens_processed if thread_id in self.sessions else 0

    def compaction_count(self, thread_id: str) -> int:
        # Baseline has no compact memory.
        return 0

    def memory_file_size(self, user_id: str) -> int:
        # Baseline has no persistent memory file, so memory growth is always 0.
        return 0

    def _reply_offline(self, thread_id: str, message: str) -> dict[str, Any]:
        from memory_store import extract_profile_updates

        state = self.sessions.setdefault(thread_id, SessionState())
        state.messages.append({"role": "user", "content": message})

        low = message.casefold()
        is_question = "?" in message or any(word in low for word in ("tên", "ở đâu", "làm nghề", "đồ uống", "món ăn", "nuôi"))
        facts: dict[str, str] = {}
        if is_question:
            for prior in state.messages:
                if prior["role"] == "user":
                    facts.update(extract_profile_updates(prior["content"]))

        parts: list[str] = []
        if "tên" in low and facts.get("name"):
            parts.append(f"Tên mình là {facts['name']}.")
        if ("ở đâu" in low or "đang ở" in low or "nơi ở" in low) and facts.get("location"):
            parts.append(f"Mình đang ở {facts['location']}.")
        if "làm nghề" in low or "nghề nghiệp" in low:
            if facts.get("profession"):
                parts.append(f"Mình làm {facts['profession']}.")
        if "đồ uống" in low and facts.get("favorite_drink"):
            parts.append(f"Đồ uống yêu thích là {facts['favorite_drink']}.")
        if "món ăn" in low and facts.get("favorite_food"):
            parts.append(f"Món ăn yêu thích là {facts['favorite_food']}.")
        if "nuôi" in low or "con gì" in low:
            if facts.get("pet"):
                parts.append(f"Mình nuôi {facts['pet']}.")
        if "style" in low or "trả lời" in low:
            if facts.get("response_style"):
                parts.append(f"Mình thích trả lời {facts['response_style']}.")
        if "python" in low or "ai" in low or "quan tâm" in low:
            if facts.get("interests"):
                parts.append(f"Mình quan tâm {facts['interests']}.")

        response = " ".join(parts) if parts else ("Mình chưa lưu thông tin đó trong phiên hiện tại." if is_question else "Đã ghi nhận.")
        state.messages.append({"role": "assistant", "content": response})
        state.token_usage += estimate_tokens(message) + estimate_tokens(response)
        prompt_tokens = sum(estimate_tokens(str(item["content"])) for item in state.messages)
        state.prompt_tokens_processed += prompt_tokens
        return {"response": response, "prompt_tokens": prompt_tokens, "mode": "offline"}

    def _maybe_build_langchain_agent(self):
        """TUỲ CHỌN (bonus live mode) — bỏ qua được nếu chỉ làm offline.

        Optionally wire `create_agent` + `InMemorySaver` here.

        Use `build_chat_model(self.config.model)` so the baseline can run with any supported provider.
        """

        return build_chat_model(self.config.model)

    def _reply_live(self, thread_id: str, message: str) -> dict[str, Any]:
        state = self.sessions.setdefault(thread_id, SessionState())
        history = "\n".join(
            f"{item['role']}: {item['content']}" for item in state.messages
        )
        prompt = f"Lịch sử thread:\n{history}\nNgười dùng: {message}" if history else message
        prompt = "Chỉ sử dụng lịch sử trong thread hiện tại.\n" + prompt
        result = self.langchain_agent.invoke(prompt)
        response = message_text(result)
        state.messages.append({"role": "user", "content": message})
        state.messages.append({"role": "assistant", "content": response})
        state.token_usage += estimate_tokens(message) + estimate_tokens(response)
        prompt_tokens = estimate_tokens(prompt)
        state.prompt_tokens_processed += prompt_tokens
        return {"response": response, "prompt_tokens": prompt_tokens, "mode": "live"}
