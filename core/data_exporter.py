"""Data export/GDPR: export user data, delete account, portability."""

from __future__ import annotations

import json
import logging
import os
import time
import zipfile
from datetime import datetime
from io import BytesIO
from pathlib import Path
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)

DATA_DIR = Path("data")


def collect_user_data(user_id: str) -> Dict[str, Any]:
    """Collect all data associated with a user for export."""
    export: Dict[str, Any] = {
        "exported_at": datetime.utcnow().isoformat(),
        "user_id": user_id,
        "sessions": [],
        "messages": [],
        "preferences": {},
        "knowledge": [],
        "metrics": [],
    }

    sessions_path = DATA_DIR / "sessions"
    if sessions_path.exists():
        for f in sorted(sessions_path.glob("*.json"))[:50]:
            try:
                data = json.loads(f.read_text(encoding="utf-8"))
                if isinstance(data, dict) and data.get("user_id") == user_id:
                    export["sessions"].append({
                        "id": data.get("id"),
                        "title": data.get("title"),
                        "created_at": data.get("created_at"),
                        "message_count": len(data.get("messages", [])),
                    })
                    export["messages"].extend(data.get("messages", []))
            except Exception as exc:
                logger.warning("Error reading session %s: %s", f, exc)

    prefs_path = DATA_DIR / "preferences" / f"{user_id}.json"
    if prefs_path.exists():
        try:
            export["preferences"] = json.loads(prefs_path.read_text(encoding="utf-8"))
        except Exception as exc:
            logger.warning("Error reading preferences: %s", exc)

    return export


def export_user_data(user_id: str) -> Optional[BytesIO]:
    """Create a ZIP file with all user data for download."""
    data = collect_user_data(user_id)
    if not data["sessions"] and not data["messages"]:
        return None

    buf = BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("export.json", json.dumps(data, indent=2, ensure_ascii=False))
        zf.writestr("readme.txt",
            f"MYTHOS AI - Data Export\n"
            f"User: {user_id}\n"
            f"Date: {datetime.utcnow().isoformat()}\n"
            f"Format: JSON\n\n"
            f"Files:\n"
            f"  export.json - All your data in JSON format\n"
        )
    buf.seek(0)
    return buf


def delete_user_data(user_id: str) -> bool:
    """Delete all data for a user (GDPR right to erasure)."""
    deleted = 0

    sessions_path = DATA_DIR / "sessions"
    if sessions_path.exists():
        for f in sessions_path.glob("*.json"):
            try:
                data = json.loads(f.read_text(encoding="utf-8"))
                if isinstance(data, dict) and data.get("user_id") == user_id:
                    f.unlink()
                    deleted += 1
            except Exception:
                continue

    prefs_path = DATA_DIR / "preferences" / f"{user_id}.json"
    if prefs_path.exists():
        prefs_path.unlink()
        deleted += 1

    logger.info("Deleted %d files for user %s", deleted, user_id)
    return True
