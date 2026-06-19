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


import json

def load_conversations(path: Path) -> list[dict[str, Any]]:
    """Read JSON conversations from disk."""
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def recall_points(answer: str, expected: list[str]) -> float:
    """Return 0 / 0.5 / 1 depending on how many expected facts appear."""
    if not expected:
        return 1.0
    matched = sum(1 for e in expected if e.lower() in answer.lower())
    ratio = matched / len(expected)
    if ratio < 0.25:
        return 0.0
    elif ratio < 0.75:
        return 0.5
    else:
        return 1.0


def heuristic_quality(answer: str, expected: list[str]) -> float:
    """Add a lightweight quality score for offline mode."""
    if "tôi không" in answer.lower() or "không tìm thấy" in answer.lower() or "không có thông tin" in answer.lower():
        return 0.0
    score = 1.0
    if len(answer) > 500:
        score -= 0.2
    if "-" in answer or "\n" in answer:
        score += 0.1
    return min(1.0, max(0.0, score))


def run_agent_benchmark(agent_name: str, agent, conversations: list[dict[str, Any]], config) -> BenchmarkRow:
    """Evaluate one agent over many conversations."""
    import shutil
    profiles_dir = config.state_dir / "profiles"
    if profiles_dir.exists():
        try:
            shutil.rmtree(profiles_dir)
        except OSError:
            pass
    profiles_dir.mkdir(parents=True, exist_ok=True)

    total_agent_tokens = 0
    total_prompt_tokens = 0
    all_recalls = []
    all_qualities = []
    total_compactions = 0
    unique_users = set()

    for conv in conversations:
        user_id = conv["user_id"]
        unique_users.add(user_id)
        thread_id = conv["id"]

        # Feed turns
        for turn in conv["turns"]:
            resp = agent.reply(user_id, thread_id, turn)
            total_agent_tokens += resp.get("tokens", 0)
            total_prompt_tokens += resp.get("prompt_tokens", 0)

        total_compactions += agent.compaction_count(thread_id)

        # Ask recall questions
        for qi, question in enumerate(conv["recall_questions"]):
            fresh_thread_id = f"{thread_id}-recall-{qi}"
            resp = agent.reply(user_id, fresh_thread_id, question["question"])
            total_agent_tokens += resp.get("tokens", 0)
            total_prompt_tokens += resp.get("prompt_tokens", 0)

            r_score = recall_points(resp["content"], question["expected_contains"])
            q_score = heuristic_quality(resp["content"], question["expected_contains"])
            all_recalls.append(r_score)
            all_qualities.append(q_score)

    total_memory_size = 0
    for user_id in unique_users:
        if hasattr(agent, "memory_file_size"):
            total_memory_size += agent.memory_file_size(user_id)
        elif hasattr(agent, "profile_store"):
            total_memory_size += agent.profile_store.file_size(user_id)

    num_convs = len(conversations) if conversations else 1
    avg_agent_tokens = total_agent_tokens / num_convs
    avg_prompt_tokens = total_prompt_tokens / num_convs
    avg_recall = sum(all_recalls) / len(all_recalls) if all_recalls else 0.0
    avg_quality = sum(all_qualities) / len(all_qualities) if all_qualities else 0.0

    return BenchmarkRow(
        agent_name=agent_name,
        agent_tokens_only=int(avg_agent_tokens),
        prompt_tokens_processed=int(avg_prompt_tokens),
        recall_score=avg_recall,
        response_quality=avg_quality,
        memory_growth_bytes=total_memory_size,
        compactions=total_compactions
    )


def format_rows(rows: list[BenchmarkRow]) -> str:
    """Print a markdown table or tabulated output."""
    from tabulate import tabulate
    data = []
    for r in rows:
        data.append([
            r.agent_name,
            f"{r.agent_tokens_only}",
            f"{r.prompt_tokens_processed}",
            f"{r.recall_score * 100:.1f}%",
            f"{r.response_quality * 100:.1f}%",
            f"{r.memory_growth_bytes} B",
            r.compactions
        ])
    headers = [
        "Agent",
        "Agent tokens only",
        "Prompt tokens processed",
        "Cross-session recall",
        "Response quality",
        "Memory growth (bytes)",
        "Compactions"
    ]
    return tabulate(data, headers=headers, tablefmt="github")


def main() -> None:
    """Run both benchmark suites."""
    import sys
    config = load_config(Path(__file__).resolve().parent.parent)

    standard_convs = load_conversations(config.data_dir / "conversations.json")
    stress_convs = load_conversations(config.data_dir / "advanced_long_context.json")

    force_offline = True
    if "--live" in sys.argv:
        force_offline = False
        print(f"Running in REAL CALL LLM (LIVE) mode using provider: {config.model.provider}")
    else:
        print("Running in OFFLINE mode (use 'python src/benchmark.py --live' to run live LLM calls)")

    print("\n=== Standard Benchmark ===")
    baseline_agent_std = BaselineAgent(config, force_offline=force_offline)
    row_baseline_std = run_agent_benchmark("Baseline Agent", baseline_agent_std, standard_convs, config)

    advanced_agent_std = AdvancedAgent(config, force_offline=force_offline)
    row_advanced_std = run_agent_benchmark("Advanced Agent", advanced_agent_std, standard_convs, config)

    print(format_rows([row_baseline_std, row_advanced_std]))

    print("\n=== Long-Context Stress Benchmark ===")
    baseline_agent_stress = BaselineAgent(config, force_offline=force_offline)
    row_baseline_stress = run_agent_benchmark("Baseline Agent", baseline_agent_stress, stress_convs, config)

    advanced_agent_stress = AdvancedAgent(config, force_offline=force_offline)
    row_advanced_stress = run_agent_benchmark("Advanced Agent", advanced_agent_stress, stress_convs, config)

    print(format_rows([row_baseline_stress, row_advanced_stress]))



if __name__ == "__main__":
    main()

