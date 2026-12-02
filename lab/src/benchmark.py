from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from agent_advanced import AdvancedAgent
from agent_baseline import BaselineAgent
from config import load_config


@dataclass
class BenchmarkRow:
    agent_name: str
    agent_tokens_only: int
    prompt_tokens_processed: int
    recall_score: float
    response_quality: float
    memory_growth_bytes: int
    compactions: int


def load_conversations(path: Path) -> list[dict[str, Any]]:
    import json
    with path.open("r", encoding="utf-8") as handle:
        data = json.load(handle)
    if not isinstance(data, list):
        raise ValueError("conversation data must be a JSON list")
    return data


def recall_points(answer: str, expected: list[str]) -> float:
    if not expected:
        return 0.0
    import unicodedata
    normalized_answer = unicodedata.normalize("NFC", answer or "").casefold()
    matches = 0
    for fact in expected:
        normalized_fact = unicodedata.normalize("NFC", fact).casefold()
        if normalized_fact and normalized_fact in normalized_answer:
            matches += 1
    if matches == len(expected):
        return 1.0
    if matches > 0:
        return 0.5
    return 0.0


def heuristic_quality(answer: str, expected: list[str]) -> float:
    import unicodedata
    normalized_answer = unicodedata.normalize("NFC", answer or "").strip().casefold()
    if not normalized_answer:
        return 0.0
    recall = recall_points(answer, expected)
    forbidden = {"không biết", "chưa lưu", "không thể"}
    penalty = 1.0 if any(word in normalized_answer for word in forbidden) else 0.0
    content_score = 3.0 * recall
    length_score = 0.5 if 4 <= len(normalized_answer) <= 500 else 0.0
    return round(max(0.0, min(5.0, content_score + length_score - penalty)), 2)


def run_agent_benchmark(agent_name: str, agent, conversations: list[dict[str, Any]], config) -> BenchmarkRow:
    thread_ids: set[str] = set()
    recall_scores: list[float] = []
    quality_scores: list[float] = []
    users = {str(conversation["user_id"]) for conversation in conversations}
    before_sizes = {user_id: agent.memory_file_size(user_id) for user_id in users}

    for conversation in conversations:
        conversation_id = str(conversation["id"])
        user_id = str(conversation["user_id"])
        training_thread = f"{conversation_id}-train"
        thread_ids.add(training_thread)
        for turn in conversation.get("turns", []):
            agent.reply(user_id, training_thread, str(turn))

        for index, recall in enumerate(conversation.get("recall_questions", [])):
            recall_thread = f"{conversation_id}-recall-{index}"
            thread_ids.add(recall_thread)
            question = str(recall["question"])
            expected = list(recall.get("expected_contains", []))
            result = agent.reply(user_id, recall_thread, question)
            answer = str(result.get("response", ""))
            recall_scores.append(recall_points(answer, expected))
            quality_scores.append(heuristic_quality(answer, expected))

    agent_tokens = sum(agent.token_usage(thread_id) for thread_id in thread_ids)
    prompt_tokens = sum(agent.prompt_token_usage(thread_id) for thread_id in thread_ids)
    compactions = sum(agent.compaction_count(thread_id) for thread_id in thread_ids)
    after_sizes = {user_id: agent.memory_file_size(user_id) for user_id in users}
    memory_growth = sum(after_sizes[user_id] - before_sizes[user_id] for user_id in users)

    recall_score = sum(recall_scores) / len(recall_scores) if recall_scores else 0.0
    quality_score = sum(quality_scores) / len(quality_scores) if quality_scores else 0.0
    return BenchmarkRow(
        agent_name=agent_name,
        agent_tokens_only=agent_tokens,
        prompt_tokens_processed=prompt_tokens,
        recall_score=round(recall_score, 4),
        response_quality=round(min(5.0, quality_score), 4),
        memory_growth_bytes=max(0, memory_growth),
        compactions=compactions,
    )


def format_rows(rows: list[BenchmarkRow]) -> str:
    headers = [
        "Agent", "Agent tokens only", "Prompt tokens processed", "Cross-session recall",
        "Response quality", "Memory growth (bytes)", "Compactions",
    ]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join([
            row.agent_name,
            str(row.agent_tokens_only),
            str(row.prompt_tokens_processed),
            str(row.recall_score),
            str(row.response_quality),
            str(row.memory_growth_bytes),
            str(row.compactions),
        ]) + " |")
    return "\n".join(lines)


def main() -> None:
    """TODO CP4: run both benchmark suites.

    Required benchmark sections:
    - Standard benchmark from `lab/raw-data/conversations.json`
    - Long-context stress benchmark from `lab/raw-data/advanced_long_context.json`

    Compare:
    - Baseline
    - Advanced

    Keep the same output columns as listed in README.md:
    - Agent tokens only
    - Prompt tokens processed
    - Cross-session recall
    - Response quality
    - Memory growth (bytes)
    - Compactions
    """

    import tempfile
    from dataclasses import replace

    root = Path(__file__).resolve().parents[2]
    config = load_config(root)
    standard = load_conversations(root / "lab/raw-data/conversations.json")
    stress = load_conversations(root / "lab/raw-data/advanced_long_context.json")

    print("## Standard benchmark")
    with tempfile.TemporaryDirectory(prefix="memory-standard-") as temp_dir:
        suite_config = replace(config, state_dir=Path(temp_dir) / "state")
        suite_config.state_dir.mkdir(parents=True, exist_ok=True)
        rows = [
            run_agent_benchmark("Baseline", BaselineAgent(suite_config, force_offline=True), standard, suite_config),
        ]
        with tempfile.TemporaryDirectory(prefix="memory-standard-advanced-") as advanced_dir:
            advanced_config = replace(suite_config, state_dir=Path(advanced_dir) / "state")
            advanced_config.state_dir.mkdir(parents=True, exist_ok=True)
            rows.append(run_agent_benchmark(
                "Advanced", AdvancedAgent(advanced_config, force_offline=True), standard, advanced_config
            ))
        print(format_rows(rows))

    print("\n## Long-context stress benchmark")
    with tempfile.TemporaryDirectory(prefix="memory-stress-") as temp_dir:
        suite_config = replace(config, state_dir=Path(temp_dir) / "state")
        suite_config.state_dir.mkdir(parents=True, exist_ok=True)
        rows = [
            run_agent_benchmark("Baseline", BaselineAgent(suite_config, force_offline=True), stress, suite_config),
        ]
        with tempfile.TemporaryDirectory(prefix="memory-stress-advanced-") as advanced_dir:
            advanced_config = replace(suite_config, state_dir=Path(advanced_dir) / "state")
            advanced_config.state_dir.mkdir(parents=True, exist_ok=True)
            rows.append(run_agent_benchmark(
                "Advanced", AdvancedAgent(advanced_config, force_offline=True), stress, advanced_config
            ))
        print(format_rows(rows))


if __name__ == "__main__":
    main()
