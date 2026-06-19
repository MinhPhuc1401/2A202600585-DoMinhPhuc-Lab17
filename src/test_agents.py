from __future__ import annotations

from pathlib import Path

from agent_advanced import AdvancedAgent
from agent_baseline import BaselineAgent
from config import load_config


def make_config(tmp_path: Path):
    """Build an isolated config for tests."""
    from config import LabConfig
    from model_provider import ProviderConfig
    return LabConfig(
        base_dir=tmp_path,
        data_dir=tmp_path / "data",
        state_dir=tmp_path / "state",
        compact_threshold_tokens=40,
        compact_keep_messages=2,
        model=ProviderConfig(provider="openai", model_name="gpt-4o-mini", temperature=0.0),
        judge_model=ProviderConfig(provider="openai", model_name="gpt-4o-mini", temperature=0.0)
    )


def test_user_markdown_read_write_edit(tmp_path: Path) -> None:
    """Verify `User.md` can be created, updated, and edited."""
    cfg = make_config(tmp_path)
    from memory_store import UserProfileStore
    store = UserProfileStore(cfg.state_dir / "profiles")
    user_id = "test_user"

    # 1. Read non-existent profile (should return default profile)
    text = store.read_text(user_id)
    assert f"Profile for {user_id}" in text

    # 2. Write profile
    profile = {"name": "Test User", "location": "Hanoi"}
    store.write_profile(user_id, profile)
    assert store.file_size(user_id) > 0

    # 3. Read profile and check values
    profile_read = store.read_profile(user_id)
    assert profile_read.get("name") == "Test User"
    assert profile_read.get("location") == "Hanoi"

    # 4. Edit profile using edit_text
    success = store.edit_text(user_id, "location: Hanoi", "location: Saigon")
    assert success is True
    profile_after = store.read_profile(user_id)
    assert profile_after.get("location") == "Saigon"


def test_compact_trigger(tmp_path: Path) -> None:
    """Verify long threads trigger compaction."""
    cfg = make_config(tmp_path)
    from memory_store import CompactMemoryManager
    manager = CompactMemoryManager(
        threshold_tokens=cfg.compact_threshold_tokens,
        keep_messages=cfg.compact_keep_messages
    )
    thread_id = "thread_1"

    # Append message 1
    manager.append(thread_id, "user", "Message 1 " * 10)
    assert manager.compaction_count(thread_id) == 0

    # Append message 2
    manager.append(thread_id, "assistant", "Message 2 " * 10)
    assert manager.compaction_count(thread_id) == 0

    # Append message 3 (exceeds 40 tokens threshold)
    manager.append(thread_id, "user", "Message 3 " * 15)
    assert manager.compaction_count(thread_id) > 0

    # Check that messages list has been reduced to keep_messages (2)
    context = manager.context(thread_id)
    assert len(context["messages"]) == cfg.compact_keep_messages
    assert context["summary"] != ""


def test_cross_session_recall(tmp_path: Path) -> None:
    """Verify advanced remembers across sessions and baseline does not."""
    cfg = make_config(tmp_path)

    # 1. Baseline Agent
    baseline = BaselineAgent(cfg, force_offline=True)
    baseline.reply("user1", "thread_1", "Chào bạn, mình tên là DũngCT.")
    
    # Same thread -> recalls
    resp = baseline.reply("user1", "thread_1", "Tên mình là gì?")
    assert "DũngCT" in resp["content"]

    # Fresh thread -> baseline does NOT recall
    resp_fresh = baseline.reply("user1", "thread_2", "Tên mình là gì?")
    assert "DũngCT" not in resp_fresh["content"]

    # 2. Advanced Agent
    advanced = AdvancedAgent(cfg, force_offline=True)
    advanced.reply("user1", "thread_1", "Chào bạn, mình tên là DũngCT.")
    
    # Same thread -> recalls
    resp = advanced.reply("user1", "thread_1", "Tên mình là gì?")
    assert "DũngCT" in resp["content"]

    # Fresh thread -> advanced recalls from User.md
    resp_fresh = advanced.reply("user1", "thread_2", "Tên mình là gì?")
    assert "DũngCT" in resp_fresh["content"]


def test_compact_reduces_prompt_load_on_long_thread(tmp_path: Path) -> None:
    """Compare prompt load of baseline vs advanced on a long thread."""
    cfg = make_config(tmp_path)

    baseline = BaselineAgent(cfg, force_offline=True)
    advanced = AdvancedAgent(cfg, force_offline=True)

    user_id = "test_user"
    thread_id = "long_thread"

    messages = [
        "Chào bạn, mình tên là DũngCT.",
        "Mình ở Đà Nẵng và đang làm backend engineer cho startup AI.",
        "Mình thích Python, AI ứng dụng và cà phê sữa đá.",
        "Mình thường chạy bộ lúc 6 giờ sáng để tỉnh táo hơn.",
        "Mình muốn bạn trả lời ngắn gọn, rõ ý và có ví dụ thực tế.",
        "Tuần này mình đang ôn lại async Python.",
        "Cuối tuần mình hay đi biển Mỹ Khê chụp ảnh.",
        "Mục tiêu học tập quý này là xây được agent nhớ người dùng tốt hơn.",
        "Bạn thử ghi nhớ các thông tin trên giúp mình nhé."
    ]

    baseline_prompt_loads = []
    advanced_prompt_loads = []

    for msg in messages:
        res_b = baseline.reply(user_id, thread_id, msg)
        res_a = advanced.reply(user_id, thread_id, msg)
        baseline_prompt_loads.append(res_b["prompt_tokens"])
        advanced_prompt_loads.append(res_a["prompt_tokens"])

    assert advanced_prompt_loads[-1] < baseline_prompt_loads[-1]



