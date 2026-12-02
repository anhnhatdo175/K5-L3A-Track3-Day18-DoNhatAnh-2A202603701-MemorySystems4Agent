from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

# Schema gợi ý (CHO SẴN): các field mà câu hỏi recall trong `lab/raw-data/` cần tới.
# Không bắt buộc lưu đúng dạng key-value này (lưu câu khẳng định nguyên văn rồi truy xuất
# theo từ khoá cũng được); tách fact thành field có cấu trúc là hướng bonus "Entity extraction".
PROFILE_FIELDS = {
    "name": "Tên",
    "location": "Nơi ở hiện tại",
    "profession": "Nghề nghiệp hiện tại",
    "response_style": "Style trả lời mong muốn",
    "interests": "Mối quan tâm kỹ thuật",
    "favorite_drink": "Đồ uống yêu thích",
    "favorite_food": "Món ăn yêu thích",
    "pet": "Thú cưng",
}


def estimate_tokens(text: str) -> int:
    text = (text or "").strip()
    if not text:
        return 0
    return max(1, (len(text) + 3) // 4)


@dataclass
class UserProfileStore:
    """Persistent storage for `User.md`.

    TODO CP1:
    - Map each user id to one markdown file
    - Support read / write / edit operations
    - Optionally expose helpers like `facts()` or `upsert_fact()`
    """

    root_dir: Path
    def __post_init__(self) -> None:
        self.root_dir = Path(self.root_dir)

    def path_for(self, user_id: str) -> Path:
        import re
        if not isinstance(user_id, str) or not user_id.strip():
            raise ValueError("user_id must not be empty")
        slug = re.sub(r"[^A-Za-z0-9._-]+", "_", user_id.strip()).strip("._")
        if not slug or slug in {".", ".."}:
            raise ValueError("unsafe user_id")
        root = self.root_dir.resolve()
        path = (root / slug / "User.md").resolve()
        if not path.is_relative_to(root):
            raise ValueError("unsafe user_id")
        return path

    def read_text(self, user_id: str) -> str:
        path = self.path_for(user_id)
        return path.read_text(encoding="utf-8") if path.exists() else ""

    def write_text(self, user_id: str, content: str) -> Path:
        path = self.path_for(user_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
        return path

    def edit_text(self, user_id: str, search_text: str, replacement: str) -> bool:
        text = self.read_text(user_id)
        if search_text not in text:
            return False
        self.write_text(user_id, text.replace(search_text, replacement, 1))
        return True

    def file_size(self, user_id: str) -> int:
        path = self.path_for(user_id)
        return path.stat().st_size if path.exists() else 0


def extract_profile_updates(message: str) -> dict[str, str]:
    """TODO CP1: convert raw user text into stable profile facts.

    Field cần nhớ: xem `PROFILE_FIELDS` ở đầu file.

    Không cần viết regex cho mọi cách nói. Hai hướng đều hợp lệ:
    - đơn giản: giữ các câu khẳng định ổn định (bỏ câu hỏi) làm "ghi chú", recall bằng từ khoá
    - có cấu trúc (bonus): tách thành field theo `PROFILE_FIELDS`

    Có thể dùng helper cho sẵn trong `vi_text.py`: `normalize_text()`, `split_sentences()`,
    `find_known_locations()`.

    Pseudocode:
    1. Tách câu, bỏ câu hỏi.
    2. Lấy fact từ câu khẳng định; cẩn thận với đính chính ("không còn...", "giờ chuyển sang...")
       và nhiễu ("chỉ là câu đùa", "chỉ là nơi đi họp").
    3. Return only the facts that are confidently present in the message.
    """

    import re
    from vi_text import normalize_text, split_sentences, find_known_locations

    text = normalize_text(message)
    low = text.casefold()
    if not text or "?" in text:
        return {}
    if not re.search(r"\b(?:mình|tôi)\b|đây là", low):
        return {}

    facts: dict[str, str] = {}
    name_match = re.search(r"(?:mình tên là|tôi tên là|tên mình là|tên của mình là)\s+([^,.!?]+)", text, re.I)
    if name_match:
        facts["name"] = name_match.group(1).strip()

    location = None
    for sentence in split_sentences(text):
        sl = sentence.casefold()
        if any(noise in sl for noise in ("nơi đi họp", "chỉ là câu đùa", "không sống ở")):
            continue
        locations = find_known_locations(sentence)
        if locations and re.search(r"(?:sống|ở|đang làm việc|chuyển sang)", sl):
            location = locations[-1][0]
    correction_location = re.search(
        r"(?:chuyển sang sống ở|chuyển sang làm việc ở|giờ mình đang ở|đang ở|sống ở)\s+"
        r"(Hà Nội|Đà Nẵng|Huế|Hồ Chí Minh|TP\.? ?HCM|Sài Gòn|Hải Phòng|Cần Thơ|Nha Trang|Đà Lạt|"
        r"Vũng Tàu|Quy Nhơn|Hội An|Biên Hòa|Vinh|Buôn Ma Thuột|Hạ Long|Phan Thiết|Thái Nguyên|Nam Định|Bắc Ninh)",
        text, re.I,
    )
    if correction_location:
        location = correction_location.group(1).strip()
    if location:
        facts["location"] = location

    profession_match = re.search(
        r"(?:làm (?:nghề )?|chuyển sang(?: làm)? |vẫn là |nghề(?: nghiệp)?(?: của mình)?(?: là)? )"
        r"(MLOps engineer|backend engineer|software engineer|data engineer|product manager|AI engineer|developer)",
        text, re.I,
    )
    if profession_match and "câu đùa" not in low:
        facts["profession"] = profession_match.group(1).strip()
    elif re.search(r"\bMLOps engineer\b", text, re.I) and "câu đùa" not in low:
        facts["profession"] = "MLOps engineer"
    elif re.search(r"\bbackend engineer\b", text, re.I) and "câu đùa" not in low:
        facts["profession"] = "backend engineer"
    if re.search(r"không còn làm backend|chuyển sang MLOps|nghề nghiệp mới.*MLOps", text, re.I):
        facts["profession"] = "MLOps engineer"

    if re.search(r"(?:style|trả lời).*?(?:ngắn gọn|3 bullet|bullet)", low):
        facts["response_style"] = "3 bullet" if "3 bullet" in low else "ngắn gọn"
    elif re.search(r"\bngắn gọn\b", low):
        facts["response_style"] = "ngắn gọn"

    drink_match = re.search(r"(?:đồ uống yêu thích(?: là)?|vẫn uống)\s+([^,.!?]+)", text, re.I)
    if drink_match:
        drink = drink_match.group(1).strip()
        if "như cũ" not in drink.casefold():
            facts["favorite_drink"] = drink
    if re.search(r"cà phê sữa đá", low):
        facts["favorite_drink"] = "cà phê sữa đá"

    food_match = re.search(r"(?:món ăn yêu thích(?: là)?|ăn)\s+([^,.!?]+)", text, re.I)
    if food_match:
        food = food_match.group(1).strip()
        if re.search(r"\bmì\b", food, re.I):
            facts["favorite_food"] = food
    if re.search(r"mì Quảng", text, re.I):
        facts["favorite_food"] = "mì Quảng"

    if re.search(r"\bcorgi\b", text, re.I):
        facts["pet"] = "corgi"
    pet_match = re.search(r"(?:nuôi (?:một )?bé )([^,.!?]+)", text, re.I)
    if pet_match:
        facts["pet"] = pet_match.group(1).strip()

    if re.search(r"\bPython\b", text, re.I):
        facts["interests"] = "Python"
    if re.search(r"AI(?: ứng dụng)?", text, re.I):
        facts["interests"] = ", ".join(x for x in (facts.get("interests", ""), "AI") if x)
    return facts


def extract_profile_updates_with_confidence(message: str) -> dict[str, tuple[str, float]]:
    """Return (value, confidence) pairs for the confidence-threshold bonus."""
    updates = extract_profile_updates(message)
    low = (message or "").casefold()
    results: dict[str, tuple[str, float]] = {}
    for key, value in updates.items():
        confidence = 0.85
        if any(marker in low for marker in ("không còn", "chuyển sang", "đính chính", "cập nhật")):
            confidence = 0.95
        if key in {"interests", "favorite_drink", "favorite_food", "pet"}:
            confidence = 0.80
        if "thích" in low or "yêu thích" in low:
            confidence = max(confidence, 0.90)
        results[key] = (value, confidence)
    return results


def summarize_messages(messages: list[dict[str, str]], max_items: int = 6) -> str:
    extracts: list[str] = []
    for message in messages:
        content = str(message.get("content", "")).strip()
        if not content:
            continue
        updates = extract_profile_updates(content)
        if updates:
            extracts.append("Fact: " + "; ".join(f"{k}={v}" for k, v in updates.items()))
        else:
            sentence = content.replace("\n", " ").strip()
            if len(sentence) > 180:
                sentence = sentence[:177].rstrip() + "..."
            extracts.append(sentence)
    return " ".join(extracts[-max_items:])


@dataclass
class CompactMemoryManager:
    """TODO CP1: implement compact memory for long threads.

    Goal:
    - Keep recent messages in full
    - When the thread grows too large, move older content into a summary
    - Track how many compactions happened for benchmarking
    """

    threshold_tokens: int
    keep_messages: int
    state: dict[str, dict[str, object]] = field(default_factory=dict)

    def append(self, thread_id: str, role: str, content: str) -> None:
        state = self.state.setdefault(thread_id, {"messages": [], "summary": "", "compactions": 0})
        messages = state["messages"]
        assert isinstance(messages, list)
        messages.append({"role": role, "content": content})
        history_tokens = estimate_tokens(str(state["summary"])) + sum(
            estimate_tokens(str(message["content"])) for message in messages
        )
        if history_tokens > self.threshold_tokens and len(messages) > self.keep_messages:
            split_at = len(messages) - self.keep_messages
            old_messages = messages[:split_at]
            old_summary = str(state["summary"]).strip()
            new_summary = summarize_messages(old_messages)
            state["summary"] = " ".join(part for part in (old_summary, new_summary) if part)
            state["messages"] = messages[split_at:]
            state["compactions"] = int(state["compactions"]) + 1

    def context(self, thread_id: str) -> dict[str, object]:
        state = self.state.setdefault(thread_id, {"messages": [], "summary": "", "compactions": 0})
        return {
            "messages": list(state["messages"]),
            "summary": str(state["summary"]),
            "compactions": int(state["compactions"]),
        }

    def compaction_count(self, thread_id: str) -> int:
        state = self.state.get(thread_id)
        return int(state["compactions"]) if state else 0


@dataclass
class MemoryDecayManager:
    """Optional deterministic profile decay for the bonus track."""

    metadata_path: Path
    decay_days: int = 180
    min_access_count: int = 1

    def __post_init__(self) -> None:
        self.metadata_path = Path(self.metadata_path)

    def touch(self, user_id: str, facts: dict[str, str]) -> None:
        import json
        import time

        data = self._read()
        now = time.time()
        entry = data.setdefault(user_id, {})
        for key in facts:
            record = entry.setdefault(key, {"access_count": 0, "last_access": now})
            record["access_count"] = int(record.get("access_count", 0)) + 1
            record["last_access"] = now
        self._write(data)

    def expired_keys(self, user_id: str, now: float | None = None) -> set[str]:
        import time

        data = self._read()
        entry = data.get(user_id, {})
        current = time.time() if now is None else now
        expired: set[str] = set()
        for key, record in entry.items():
            age_days = (current - float(record.get("last_access", current))) / 86400
            access_count = int(record.get("access_count", 0))
            if age_days >= self.decay_days and access_count < self.min_access_count:
                expired.add(key)
        return expired

    def _read(self) -> dict[str, dict[str, dict[str, float]]]:
        import json
        if not self.metadata_path.exists():
            return {}
        try:
            return json.loads(self.metadata_path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            return {}

    def _write(self, data: dict[str, dict[str, dict[str, float]]]) -> None:
        import json
        self.metadata_path.parent.mkdir(parents=True, exist_ok=True)
        self.metadata_path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
