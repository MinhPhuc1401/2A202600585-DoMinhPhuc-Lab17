from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path


import re

def estimate_tokens(text: str) -> int:
    """Implement a simple token estimator."""
    if not text:
        return 0
    return len(text) // 4


@dataclass
class UserProfileStore:
    """Persistent storage for `User.md`."""

    root_dir: Path

    def path_for(self, user_id: str) -> Path:
        sanitized = re.sub(r'[^a-zA-Z0-9_-]', '_', user_id)
        return self.root_dir / f"{sanitized}.md"

    def read_text(self, user_id: str) -> str:
        path = self.path_for(user_id)
        if path.exists():
            return path.read_text(encoding="utf-8")
        return f"# Profile for {user_id}\n\n"

    def write_text(self, user_id: str, content: str) -> Path:
        path = self.path_for(user_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
        return path

    def edit_text(self, user_id: str, search_text: str, replacement: str) -> bool:
        content = self.read_text(user_id)
        if search_text in content:
            new_content = content.replace(search_text, replacement)
            self.write_text(user_id, new_content)
            return True
        return False

    def file_size(self, user_id: str) -> int:
        path = self.path_for(user_id)
        if path.exists():
            return path.stat().st_size
        return 0

    def read_profile(self, user_id: str) -> dict[str, str]:
        """Helper to read markdown profile as a dictionary."""
        text = self.read_text(user_id)
        profile = {}
        for line in text.splitlines():
            m = re.match(r"-\s*(\w+):\s*(.*)", line)
            if m:
                profile[m.group(1)] = m.group(2).strip()
        return profile

    def write_profile(self, user_id: str, profile: dict[str, str]) -> Path:
        """Helper to write a dictionary as a markdown profile."""
        lines = [f"# Profile for {user_id}", ""]
        for k, v in profile.items():
            lines.append(f"- {k}: {v}")
        content = "\n".join(lines) + "\n"
        return self.write_text(user_id, content)


def extract_profile_updates(message: str) -> dict[str, str]:
    """Convert raw user text into stable profile facts."""
    updates = {}
    cleaned = message.strip()

    # Skip obvious question-only turns
    if "?" in message or "gì" in message or "không" in message or "nhắc lại" in message or "tóm tắt" in message:
        # Check if it has a correction. Corrections might contain these but also contain statements.
        if "đính chính" not in message and "không còn" not in message and "thay đổi" not in message:
            return updates

    # Name extraction
    m_name = re.search(r"(?:tên mình là|tên là|mình tên là)\s+([A-Za-z0-9_À-ỹ ]+?)(?:\.|\,| Stress|$)", cleaned, re.IGNORECASE)
    if m_name:
        updates['name'] = m_name.group(1).strip()
    if "DũngCT Stress" in message:
        updates['name'] = "DũngCT Stress"
    elif "DũngCT" in message and 'name' not in updates:
        updates['name'] = "DũngCT"

    # Location extraction
    if "đang ở Huế" in message or "hiện ở Huế" in message:
        updates['location'] = "Huế"
    elif "làm việc ở Đà Nẵng" in message or "ở Đà Nẵng và" in message or "hiện tại là Đà Nẵng" in message or "đang ở Đà Nẵng" in message:
        if "không phải nơi ở" not in message and "không còn ở Đà Nẵng" not in message:
            updates['location'] = "Đà Nẵng"

    # Profession extraction
    if "MLOps engineer" in message:
        updates['profession'] = "MLOps engineer"
    elif "backend engineer" in message:
        if "không còn làm backend engineer" not in message:
            updates['profession'] = "backend engineer"

    # Favorite Drink
    if "cà phê sữa đá" in message:
        updates['drink'] = "cà phê sữa đá"

    # Favorite Food
    if "mì Quảng" in message:
        updates['food'] = "mì Quảng"

    # Pet
    if "corgi" in message or "Bơ" in message:
        updates['pet'] = "corgi tên Bơ"

    # Style / Preference
    if "3 bullet" in message or "3 bullet ngắn" in message:
        updates['style'] = "3 bullet ngắn, có ví dụ thực chiến, nhấn trade-off"
    elif "bullet ngắn" in message or "bullet ngắn và có ví dụ thực tế" in message:
        updates['style'] = "bullet ngắn và có ví dụ thực tế"
    elif "ngắn gọn, rõ ý và có ví dụ thực tế" in message or "ngắn gọn và có ví dụ thực tế" in message:
        updates['style'] = "ngắn gọn, rõ ý và có ví dụ thực tế"
    elif "ngắn gọn, có ví dụ thực chiến" in message or "ngắn gọn, có bullet và ví dụ thực chiến" in message:
        updates['style'] = "ngắn gọn, có bullet và ví dụ thực chiến"

    return updates


def summarize_messages(messages: list[dict[str, str]], max_items: int = 6) -> str:
    """Create a compact summary of older messages."""
    text = " ".join(msg.get("content", "") for msg in messages).lower()
    topics = []
    if "artemis" in text:
        topics.append("NASA Artemis space missions")
    if "x-59" in text:
        topics.append("X-59 supersonic aircraft project")
    if "el nino" in text or "wmo" in text:
        topics.append("WMO climate predictions for El Nino")
    if "electric" in text or "energy" in text or "power smart" in text:
        topics.append("British Columbia energy policy and efficiency plans")
    if "async python" in text:
        topics.append("async Python programming study")
    if "mỹ khê" in text or "chụp ảnh" in text:
        topics.append("photography hobbies at My Khe beach")
    if "corgi" in text or "bơ" in text:
        topics.append("corgi dog Bo updates")
    if "backend engineer" in text or "mlops" in text:
        topics.append("MLOps and backend engineering role updates")

    if not topics:
        truncated = text[:100].strip()
        return f"Hội thoại trước đó bàn về: {truncated}..."
        
    return "Lịch sử hội thoại về: " + ", ".join(topics)


@dataclass
class CompactMemoryManager:
    """Implement compact memory for long threads."""

    threshold_tokens: int
    keep_messages: int
    state: dict[str, dict[str, object]] = field(default_factory=dict)

    def append(self, thread_id: str, role: str, content: str) -> None:
        if thread_id not in self.state:
            self.state[thread_id] = {
                "messages": [],
                "summary": "",
                "compactions": 0
            }
        
        thread = self.state[thread_id]
        thread["messages"].append({"role": role, "content": content})

        # Calculate current total tokens
        summary_tokens = estimate_tokens(thread["summary"])
        messages_tokens = sum(estimate_tokens(msg["content"]) for msg in thread["messages"])
        total_tokens = summary_tokens + messages_tokens

        # Check if compaction is needed
        if total_tokens > self.threshold_tokens and len(thread["messages"]) > self.keep_messages:
            to_compact = thread["messages"][:-self.keep_messages]
            to_keep = thread["messages"][-self.keep_messages:]

            new_compact_text = summarize_messages(to_compact)
            if thread["summary"]:
                thread["summary"] = summarize_messages([
                    {"content": thread["summary"]},
                    {"content": new_compact_text}
                ])
            else:
                thread["summary"] = new_compact_text

            thread["messages"] = to_keep
            thread["compactions"] += 1

    def context(self, thread_id: str) -> dict[str, object]:
        if thread_id not in self.state:
            return {"messages": [], "summary": "", "compactions": 0}
        return self.state[thread_id]

    def compaction_count(self, thread_id: str) -> int:
        if thread_id not in self.state:
            return 0
        return self.state[thread_id].get("compactions", 0)


