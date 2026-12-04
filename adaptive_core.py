"""
AdaptiveLLM core engine.

One shared implementation used by both the Tkinter desktop app (desktop.py)
and the command-line interface (chat.py): database, persistent memory,
conversations, search, guards, settings, model loading and generation.

The model is the language component; Python is the controller; SQLite is the
persistent memory; search providers are external tools.
"""
from __future__ import annotations

import copy
import json
import logging
import os
import re
import shutil
import socket
import sqlite3
import sys
import threading
import time
import urllib.parse
import urllib.request
from contextlib import contextmanager
from datetime import datetime, timezone
from logging.handlers import RotatingFileHandler
from pathlib import Path

APP_NAME = "AdaptiveLLM"
VERSION = "2.0.0"

# ---------------------------------------------------------------- paths
PROJECT_DIR = Path(__file__).resolve().parent
USER_ROOT = Path(
    os.environ.get("ADAPTIVELLM_HOME")
    or (Path(os.environ.get("LOCALAPPDATA", PROJECT_DIR)) / APP_NAME)
)
DATA_DIR = USER_ROOT / "data"
LOG_DIR = USER_ROOT / "logs"
BACKUP_DIR = USER_ROOT / "backups"

DB_PATH = DATA_DIR / "adaptive_memory.sqlite3"
SETTINGS_PATH = USER_ROOT / "settings.json"
TRAINING_PATH = DATA_DIR / "training_data.jsonl"
ADAPTER_DIR = (USER_ROOT if getattr(sys, "frozen", False) else PROJECT_DIR) / "lora_adapter"
PROJECT_DB = PROJECT_DIR / "adaptive_memory.sqlite3"

DEFAULT_MODEL = "smollm2-360m-instruct"
CONTEXT_LIMIT = 8192
PROMPT_RESERVE = 96

MEMORY_CATEGORIES = (
    "identity",
    "location",
    "preference",
    "personal",
    "explicit",
    "general",
)

# ---------------------------------------------------------------- settings
DEFAULT_SETTINGS = {
    "appearance": {
        "theme": "dark",
        "font_size": 11,
        "message_spacing": 8,
        "time_format": "12h",
    },
    "model": {
        "name": DEFAULT_MODEL,
        "max_new_tokens": 300,
        "temperature": 0.6,
        "top_p": 0.9,
        "repetition_penalty": 1.12,
        "load_on_start": True,
    },
    "search": {
        "web_enabled": True,
        "wikipedia_enabled": True,
        "limit": 5,
        "timeout": 10,
    },
    "memory": {
        "auto_capture": True,
        "retrieval": True,
    },
    "scope": {
        "purpose": (
            "You are AdaptiveLLM, a locally running general-purpose AI assistant. "
            "Your purpose is to help users learn, research, solve problems, "
            "understand complex subjects, and accomplish tasks using your "
            "available capabilities."
        ),
        "knowledge": (
            "General knowledge\nScience\nTechnology\nComputer programming\n"
            "Artificial intelligence\nHistory\nMathematics\nResearch\n"
            "Education\nBusiness\nWriting and communication\nCybersecurity"
        ),
        "behavior": (
            "Answer questions directly. Be plain, clear and conversational. "
            "Admit uncertainty instead of guessing. Avoid repetition and filler."
        ),
        "restrictions": (
            "Never invent facts, sources, URLs or personal data. Never claim a "
            "search happened unless Python ran one. Do not role-play as a support "
            "desk, company or human. Respect the tool permissions below."
        ),
        "tools": {
            "web_search": True,
            "wikipedia": True,
            "memory": True,
            "training": True,
        },
        "responses": {
            "length": "balanced",
            "tone": "neutral",
            "format": "plain prose unless a list is requested",
        },
        "custom": "",
    },
    "editor": {
        "spellcheck": True,
    },
    "app": {
        "restore_last_conversation": True,
        "geometry": "",
        "last_conversation_id": None,
    },
}

_log_ready = False


def setup_logging() -> None:
    """Rotating log file; no conversation content ends up in it."""
    global _log_ready
    if _log_ready:
        return
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    handler = RotatingFileHandler(
        LOG_DIR / "adaptive.log", maxBytes=1_000_000, backupCount=3, encoding="utf-8"
    )
    handler.setFormatter(
        logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s")
    )
    root = logging.getLogger(APP_NAME)
    root.setLevel(logging.INFO)
    root.addHandler(handler)
    _log_ready = True


def log() -> logging.Logger:
    setup_logging()
    return logging.getLogger(APP_NAME)


def resource_path(relative: str) -> Path:
    """Locate a bundled asset both in source runs and in PyInstaller builds."""
    base = Path(getattr(sys, "_MEIPASS", PROJECT_DIR))
    candidate = base / relative
    if candidate.exists():
        return candidate
    return PROJECT_DIR / relative


def local_timezone_name() -> str:
    return datetime.now().astimezone().tzname() or "local time"


def format_local_time(ts, include_date: bool = False) -> str:
    """UTC storage -> local display, 12h or 24h per settings."""
    if not ts:
        return ""
    raw = str(ts)
    dt = None
    for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%dT%H:%M:%S"):
        try:
            dt = datetime.strptime(raw, fmt).replace(tzinfo=timezone.utc)
            break
        except ValueError:
            continue
    if dt is None:
        return raw
    dt = dt.astimezone()

    if load_settings()["appearance"].get("time_format") == "24h":
        clock = dt.strftime("%H:%M")
    else:
        hour = dt.strftime("%I").lstrip("0") or "12"
        clock = f"{hour}:{dt.strftime('%M')} {dt.strftime('%p')}"

    return f"{dt.strftime('%b %d')} {clock}" if include_date else clock


def now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")


# ---------------------------------------------------------------- settings I/O
def _merge(base: dict, override: dict) -> dict:
    merged = copy.deepcopy(base)
    for key, value in (override or {}).items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def validate_settings(settings: dict) -> dict:
    """Clamp and coerce values; raise ValueError on unrecoverable input."""
    s = _merge(DEFAULT_SETTINGS, settings)

    font = int(s["appearance"].get("font_size", 11))
    s["appearance"]["font_size"] = max(8, min(22, font))
    s["appearance"]["theme"] = s["appearance"].get("theme", "dark")
    s["appearance"]["time_format"] = (
        s["appearance"].get("time_format")
        if s["appearance"].get("time_format") in ("12h", "24h")
        else "12h"
    )
    s["appearance"]["message_spacing"] = max(
        0, min(30, int(s["appearance"].get("message_spacing", 8)))
    )

    m = s["model"]
    m["max_new_tokens"] = max(16, min(2048, int(m.get("max_new_tokens", 300))))
    m["temperature"] = max(0.0, min(2.0, float(m.get("temperature", 0.6))))
    m["top_p"] = max(0.05, min(1.0, float(m.get("top_p", 0.9))))
    m["repetition_penalty"] = max(1.0, min(2.0, float(m.get("repetition_penalty", 1.12))))
    m["load_on_start"] = bool(m.get("load_on_start", True))
    if not str(m.get("name", "")).strip():
        raise ValueError("Model name cannot be empty")

    se = s["search"]
    se["limit"] = max(1, min(20, int(se.get("limit", 5))))
    se["timeout"] = max(2, min(60, int(se.get("timeout", 10))))
    se["web_enabled"] = bool(se.get("web_enabled", True))
    se["wikipedia_enabled"] = bool(se.get("wikipedia_enabled", True))

    ed = s.setdefault("editor", {})
    ed["spellcheck"] = bool(ed.get("spellcheck", True))

    me = s["memory"]
    me["auto_capture"] = bool(me.get("auto_capture", True))
    me["retrieval"] = bool(me.get("retrieval", True))

    sc = s["scope"]
    for key in ("purpose", "knowledge", "behavior", "restrictions", "custom"):
        sc[key] = str(sc.get(key, "") or "").strip()
    tools = sc.setdefault("tools", {})
    for key in ("web_search", "wikipedia", "memory", "training"):
        tools[key] = bool(tools.get(key, True))
    responses = sc.setdefault("responses", {})
    if responses.get("length") not in ("short", "balanced", "detailed"):
        responses["length"] = "balanced"
    if responses.get("tone") not in ("neutral", "friendly", "formal"):
        responses["tone"] = "neutral"
    responses["format"] = str(
        responses.get("format") or "plain prose unless a list is requested"
    ).strip()

    s["app"]["restore_last_conversation"] = bool(
        s["app"].get("restore_last_conversation", True)
    )
    return s


def load_settings() -> dict:
    if SETTINGS_PATH.exists():
        try:
            with SETTINGS_PATH.open(encoding="utf-8") as fh:
                return validate_settings(json.load(fh))
        except Exception as exc:  # corrupt file: keep defaults, do not crash
            log().warning("settings unreadable (%s); using defaults", exc)
    return validate_settings({})


def save_settings(settings: dict) -> dict:
    settings = validate_settings(settings)
    USER_ROOT.mkdir(parents=True, exist_ok=True)
    tmp = SETTINGS_PATH.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8") as fh:
        json.dump(settings, fh, indent=2)
    tmp.replace(SETTINGS_PATH)
    return settings


DICTIONARY_PATH = USER_ROOT / "dictionary.txt"


def load_personal_words() -> list[str]:
    """Words the user added to the spell checker, one per line."""
    if not DICTIONARY_PATH.exists():
        return []
    try:
        lines = DICTIONARY_PATH.read_text(encoding="utf-8").splitlines()
    except OSError:
        return []
    seen = []
    for line in lines:
        word = line.strip().lower()
        if word and word not in seen:
            seen.append(word)
    return seen


def add_personal_word(word: str) -> str:
    word = (word or "").strip().strip("\"'.,!?;:()[]").lower()
    if not word:
        raise ValueError("Word cannot be empty")
    words = load_personal_words()
    if word not in words:
        words.append(word)
        words.sort()
        USER_ROOT.mkdir(parents=True, exist_ok=True)
        DICTIONARY_PATH.write_text("\n".join(words) + "\n", encoding="utf-8")
    return word


# ---------------------------------------------------------------- database
SCHEMA = """
CREATE TABLE IF NOT EXISTS memories (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    fact TEXT NOT NULL,
    category TEXT NOT NULL DEFAULT 'general',
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);
CREATE TABLE IF NOT EXISTS messages (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    role TEXT NOT NULL,
    content TEXT NOT NULL,
    meta TEXT,
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);
CREATE TABLE IF NOT EXISTS training_examples (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    question TEXT NOT NULL,
    answer TEXT NOT NULL,
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);
CREATE TABLE IF NOT EXISTS conversations (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    title TEXT NOT NULL,
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);
CREATE TABLE IF NOT EXISTS search_log (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    conversation_id INTEGER,
    query TEXT NOT NULL,
    provider TEXT NOT NULL,
    ok INTEGER NOT NULL,
    result_count INTEGER NOT NULL DEFAULT 0,
    results_json TEXT NOT NULL DEFAULT '[]',
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);
"""


@contextmanager
def db():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH, timeout=30)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA foreign_keys=ON")
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def _copy_database(src: Path, dst: Path) -> None:
    """Safe copy through SQLite's backup API; never overwrites."""
    if dst.exists():
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    source = sqlite3.connect(src)
    target = sqlite3.connect(dst)
    try:
        source.backup(target)
        check = target.execute("PRAGMA integrity_check").fetchone()[0]
        if check != "ok":
            raise RuntimeError(f"integrity check failed on copy: {check}")
    finally:
        source.close()
        target.close()
    log().info("copied existing database to %s", dst)


def init_database() -> None:
    """Create/migrate the schema. Additive and transactional; preserves data."""
    if not DB_PATH.exists() and PROJECT_DB.exists() and DB_PATH != PROJECT_DB:
        _copy_database(PROJECT_DB, DB_PATH)

    with db() as conn:
        conn.executescript(SCHEMA)
        columns = {row["name"] for row in conn.execute("PRAGMA table_info(messages)")}
        if "conversation_id" not in columns:
            conn.execute("ALTER TABLE messages ADD COLUMN conversation_id INTEGER")
        if "meta" not in columns:
            conn.execute("ALTER TABLE messages ADD COLUMN meta TEXT")

        legacy_id = None
        orphans = conn.execute(
            "SELECT COUNT(*) FROM messages WHERE conversation_id IS NULL"
        ).fetchone()[0]
        if orphans:
            row = conn.execute(
                "SELECT id FROM conversations WHERE title = ? ORDER BY id LIMIT 1",
                ("Imported CLI history",),
            ).fetchone()
            if row:
                legacy_id = row["id"]
            else:
                cur = conn.execute(
                    "INSERT INTO conversations (title, created_at, updated_at) VALUES (?, ?, ?)",
                    ("Imported CLI history", now_iso(), now_iso()),
                )
                legacy_id = cur.lastrowid
            conn.execute(
                "UPDATE messages SET conversation_id = ? WHERE conversation_id IS NULL",
                (legacy_id,),
            )

        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_messages_conversation "
            "ON messages (conversation_id, id)"
        )
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_search_conversation "
            "ON search_log (conversation_id, id)"
        )
    log().info("database ready at %s", DB_PATH)


# ---------------------------------------------------------------- memory
def normalize_memory(text: str) -> str:
    cleaned = " ".join(text.strip().split())
    cleaned = re.sub(r"[\"'\u201c\u201d\u2018\u2019]", "", cleaned)
    return cleaned.strip(" .,!;:").casefold()


def dedupe_memories(conn: sqlite3.Connection) -> int:
    seen = set()
    removed = 0
    rows = conn.execute("SELECT id, fact FROM memories ORDER BY id DESC").fetchall()
    for row in rows:
        key = normalize_memory(row["fact"])
        if not key or key in seen:
            conn.execute("DELETE FROM memories WHERE id = ?", (row["id"],))
            removed += 1
        else:
            seen.add(key)
    return removed


def add_memory(conn, fact: str, category: str = "general") -> bool:
    fact = " ".join(fact.strip().split())
    if not fact:
        return False
    if category not in MEMORY_CATEGORIES:
        category = "general"
    key = normalize_memory(fact)
    for row in conn.execute("SELECT id, fact FROM memories").fetchall():
        if normalize_memory(row["fact"]) == key:
            conn.execute(
                "UPDATE memories SET fact = ?, category = ? WHERE id = ?",
                (fact, category, row["id"]),
            )
            return True
    conn.execute(
        "INSERT INTO memories (fact, category) VALUES (?, ?)", (fact, category)
    )
    return True


def update_memory(conn, memory_id: int, fact: str, category: str) -> bool:
    if category not in MEMORY_CATEGORIES:
        category = "general"
    conn.execute(
        "UPDATE memories SET fact = ?, category = ? WHERE id = ?",
        (" ".join(fact.split()), category, memory_id),
    )
    return True


def delete_memory(conn, memory_id: int) -> int:
    cur = conn.execute("DELETE FROM memories WHERE id = ?", (memory_id,))
    return cur.rowcount


def delete_memories_containing(conn, text: str) -> int:
    cur = conn.execute("DELETE FROM memories WHERE fact LIKE ?", (f"%{text}%",))
    return cur.rowcount


def list_memories(conn, search: str = "", category: str = "") -> list[sqlite3.Row]:
    query = "SELECT * FROM memories WHERE 1=1"
    args: list = []
    if search:
        query += " AND fact LIKE ?"
        args.append(f"%{search}%")
    if category:
        query += " AND category = ?"
        args.append(category)
    query += " ORDER BY id DESC"
    return conn.execute(query, args).fetchall()


def memory_categories(conn) -> list[str]:
    rows = conn.execute(
        "SELECT DISTINCT category FROM memories ORDER BY category"
    ).fetchall()
    return [row["category"] for row in rows]


def extract_saved_name(conn) -> str | None:
    for row in conn.execute("SELECT fact FROM memories ORDER BY id DESC"):
        match = re.search(
            r"(?:User's name is|My name is|Name:)\s*(.+)", row["fact"], re.IGNORECASE
        )
        if match:
            return match.group(1).strip().rstrip(".!?")
    return None


def saved_location(conn):
    return conn.execute(
        "SELECT fact FROM memories WHERE category = 'location' ORDER BY id DESC LIMIT 1"
    ).fetchone()


LOCATION_PATTERNS = [
    (r"^my (?:location|city|town|hometown) is\s+(.+?)\s*[.!?]*$", "User's location is {value}"),
    (r"^i live in\s+(.+?)\s*[.!?]*$", "User lives in {value}"),
    (r"^i(?:'m| am) (?:located|based) in\s+(.+?)\s*[.!?]*$", "User is based in {value}"),
    (r"^i(?:'m| am) from\s+(.+?)\s*[.!?]*$", "User is from {value}"),
    (r"^i(?:'m| am) currently (?:in|at)\s+(.+?)\s*[.!?]*$", "User is currently in {value}"),
]

CAPTURE_PATTERNS = [
    (r"^my name is\s+(.+?)\s*[.!?]*$", "identity", "User's name is {value}"),
    (r"^i am called\s+(.+?)\s*[.!?]*$", "identity", "User's name is {value}"),
    (r"^call me\s+(.+?)\s*[.!?]*$", "identity", "User's name is {value}"),
    (r"^i like\s+(.+?)\s*[.!?]*$", "preference", "User likes {value}"),
    (r"^i prefer\s+(.+?)\s*[.!?]*$", "preference", "User prefers {value}"),
    (r"^remember that\s+(.+?)\s*[.!?]*$", "explicit", "{value}"),
]


def capture_memory(conn, user_text: str) -> str | None:
    """Recognize explicit personal facts and persist them. Returns the fact."""
    if not load_settings()["scope"]["tools"]["memory"]:
        return None
    text = user_text.strip()

    for pattern, template in LOCATION_PATTERNS:
        match = re.match(pattern, text, re.IGNORECASE)
        if match:
            value = match.group(1).strip().rstrip(".!?").strip()
            if not value or len(value) > 80:
                return None
            fact = template.format(value=value)
            # only the current location is kept
            conn.execute("DELETE FROM memories WHERE category = 'location'")
            add_memory(conn, fact, "location")
            return fact

    for pattern, category, template in CAPTURE_PATTERNS:
        match = re.match(pattern, text, re.IGNORECASE)
        if match:
            value = match.group(1).strip().rstrip(".!?").strip()
            if not value or len(value) > 200:
                return None
            fact = template.format(value=value)
            add_memory(conn, fact, category)
            return fact

    favorite = re.match(
        r"^my favorite\s+(.+?)\s+is\s+(.+?)\s*[.!?]*$", text, re.IGNORECASE
    )
    if favorite:
        fact = f"User's favorite {favorite.group(1)} is {favorite.group(2)}"
        add_memory(conn, fact, "preference")
        return fact

    return None


def normalize_question(text: str) -> str:
    text = text.lower().strip().replace("\u2019", "'")
    text = re.sub(r"[?!.,]+$", "", text)
    return re.sub(r"\s+", " ", text)


NAME_QUESTIONS = {
    "what is my name", "what's my name", "whats my name", "do you know my name",
    "do you remember my name", "tell me my name", "who am i",
    "what should you call me", "what do you call me",
}

LOCATION_QUESTIONS = {
    "where do i live", "where am i from", "where am i located", "where do i stay",
    "what is my location", "what's my location", "whats my location",
    "what is my city", "what's my city", "whats my city",
    "what is my hometown", "what's my hometown",
}


def deterministic_answer(conn, user_text: str) -> str | None:
    """Exact answers from the database; never ask the model to recall these."""
    q = normalize_question(user_text)

    if q in NAME_QUESTIONS:
        name = extract_saved_name(conn)
        return f"Your name is {name}." if name else "I don't have your name saved yet."

    if q in LOCATION_QUESTIONS:
        row = saved_location(conn)
        return f"{row['fact']}." if row else "I don't have your location saved yet."

    if q in {"what do you know about me", "what do you remember about me"}:
        rows = list_memories(conn)
        if not rows:
            return "I don't have anything saved about you yet."
        return "Saved facts:\n" + "\n".join(f"- {r['fact']}" for r in rows)

    if q in {"what are my preferences", "what do i like"}:
        rows = conn.execute(
            "SELECT fact FROM memories WHERE category = 'preference' ORDER BY id DESC"
        ).fetchall()
        if not rows:
            return "I don't have any preferences saved yet."
        return "\n".join(f"- {r['fact']}" for r in rows)

    return None


# ---------------------------------------------------------------- conversations
def make_title(text: str) -> str:
    cleaned = " ".join(text.strip().split())
    if len(cleaned) > 48:
        cleaned = cleaned[:48].rstrip() + "..."
    return cleaned or "New conversation"


def create_conversation(conn, title: str = "New conversation") -> int:
    cur = conn.execute(
        "INSERT INTO conversations (title, created_at, updated_at) VALUES (?, ?, ?)",
        (title, now_iso(), now_iso()),
    )
    return int(cur.lastrowid)


def list_conversations(conn) -> list[sqlite3.Row]:
    return conn.execute(
        """
        SELECT c.*, COUNT(m.id) AS message_count
        FROM conversations c
        LEFT JOIN messages m ON m.conversation_id = c.id
        GROUP BY c.id
        ORDER BY c.updated_at DESC, c.id DESC
        """
    ).fetchall()


def rename_conversation(conn, conversation_id: int, title: str) -> None:
    conn.execute(
        "UPDATE conversations SET title = ?, updated_at = ? WHERE id = ?",
        (title.strip() or "Untitled", now_iso(), conversation_id),
    )


def delete_conversation(conn, conversation_id: int) -> None:
    conn.execute("DELETE FROM messages WHERE conversation_id = ?", (conversation_id,))
    conn.execute("DELETE FROM conversations WHERE id = ?", (conversation_id,))


def touch_conversation(conn, conversation_id: int) -> None:
    conn.execute(
        "UPDATE conversations SET updated_at = ? WHERE id = ?",
        (now_iso(), conversation_id),
    )


def add_message(conn, conversation_id: int, role: str, content: str, meta=None) -> int:
    cur = conn.execute(
        "INSERT INTO messages (conversation_id, role, content, meta, created_at) "
        "VALUES (?, ?, ?, ?, ?)",
        (
            conversation_id,
            role,
            content,
            json.dumps(meta) if meta else None,
            now_iso(),
        ),
    )
    touch_conversation(conn, conversation_id)
    return int(cur.lastrowid)


def get_messages(conn, conversation_id: int, limit: int | None = None):
    query = "SELECT * FROM messages WHERE conversation_id = ? ORDER BY id"
    args: list = [conversation_id]
    if limit:
        query = (
            "SELECT * FROM (SELECT * FROM messages WHERE conversation_id = ? "
            "ORDER BY id DESC LIMIT ?) ORDER BY id"
        )
        args.append(limit)
    return conn.execute(query, args).fetchall()


def recent_history(conn, conversation_id: int, limit: int = 10) -> list[dict]:
    rows = conn.execute(
        "SELECT role, content FROM messages WHERE conversation_id = ? ORDER BY id DESC LIMIT ?",
        (conversation_id, limit),
    ).fetchall()
    return [{"role": r["role"], "content": r["content"]} for r in reversed(rows)]


def clear_conversation(conn, conversation_id: int) -> None:
    conn.execute("DELETE FROM messages WHERE conversation_id = ?", (conversation_id,))
    touch_conversation(conn, conversation_id)


def find_or_create_conversation(conn, title: str) -> int:
    row = conn.execute(
        "SELECT id FROM conversations WHERE title = ? ORDER BY id LIMIT 1", (title,)
    ).fetchone()
    return row["id"] if row else create_conversation(conn, title)


# ---------------------------------------------------------------- search
USER_AGENT = f"{APP_NAME}/{VERSION} (local assistant)"


def _timeout() -> int:
    try:
        return int(load_settings()["search"]["timeout"])
    except Exception:
        return 10


def get_json(url: str, params: dict | None = None, timeout: int | None = None) -> dict:
    if params:
        url = url + "?" + urllib.parse.urlencode(params)
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=timeout or _timeout()) as response:
        return json.loads(response.read().decode("utf-8", errors="replace"))


def wikipedia_search(query: str, limit: int = 5) -> list[dict]:
    settings = load_settings()
    limit = int(settings["search"]["limit"]) if limit == 5 else limit
    data = get_json(
        "https://en.wikipedia.org/w/api.php",
        {
            "action": "query",
            "list": "search",
            "srsearch": query,
            "srlimit": limit,
            "format": "json",
        },
    )
    results = []
    for page in data.get("query", {}).get("search", []):
        title = page.get("title", "Untitled")
        results.append(
            {
                "title": title,
                "snippet": re.sub(r"<[^>]+>", "", page.get("snippet", "")),
                "url": "https://en.wikipedia.org/wiki/"
                + urllib.parse.quote(title.replace(" ", "_"), safe="():"),
            }
        )
    return results


def wikipedia_summary(title: str) -> dict:
    data = get_json(
        "https://en.wikipedia.org/w/api.php",
        {
            "action": "query",
            "prop": "extracts",
            "exintro": "1",
            "explaintext": "1",
            "titles": title,
            "format": "json",
        },
    )
    pages = data.get("query", {}).get("pages", {})
    for page in pages.values():
        return {
            "title": page.get("title", title),
            "extract": page.get("extract", ""),
            "url": "https://en.wikipedia.org/wiki/"
            + urllib.parse.quote(title.replace(" ", "_"), safe="():"),
        }
    return {"title": title, "extract": "", "url": ""}


def web_search(query: str, limit: int | None = None) -> list[dict]:
    try:
        from ddgs import DDGS
    except ImportError as exc:  # pragma: no cover - dependency check
        raise RuntimeError("The ddgs package is not installed") from exc

    settings = load_settings()
    limit = int(limit or settings["search"]["limit"])
    results = []
    with DDGS(timeout=settings["search"]["timeout"]) as ddgs:
        for item in ddgs.text(query, max_results=limit):
            results.append(
                {
                    "title": item.get("title", "Untitled"),
                    "snippet": item.get("body", item.get("snippet", "")),
                    "url": item.get("href", item.get("url", "")),
                }
            )
    return results


def perform_search(
    kind: str,
    query: str,
    conn=None,
    conversation_id: int | None = None,
) -> dict:
    """Run a real search and (optionally) record provenance."""
    settings = load_settings()
    if kind == "wiki" and not settings["search"]["wikipedia_enabled"]:
        raise RuntimeError("Wikipedia search is disabled in Settings")
    if kind == "web" and not settings["search"]["web_enabled"]:
        raise RuntimeError("Web search is disabled in Settings")
    scope_tools = settings["scope"]["tools"]
    if kind == "wiki" and not scope_tools["wikipedia"]:
        raise RuntimeError("Wikipedia is disabled in Model Scope & Instructions")
    if kind == "web" and not scope_tools["web_search"]:
        raise RuntimeError("Web search is disabled in Model Scope & Instructions")
    if not query.strip():
        raise ValueError("Please provide a search query.")

    provider = "Wikipedia" if kind == "wiki" else "General web search"
    started = time.time()
    try:
        if kind == "wiki":
            results = wikipedia_search(query)
            if results:
                try:
                    summary = wikipedia_summary(results[0]["title"])
                    if summary.get("extract"):
                        results[0]["snippet"] = summary["extract"][:3500]
                        results[0]["url"] = summary["url"] or results[0]["url"]
                except Exception as exc:  # summary is optional
                    log().info("wikipedia summary failed: %s", exc)
        elif kind == "web":
            results = web_search(query)
        else:
            raise ValueError("Unknown search type.")
        ok, error = True, None
    except Exception as exc:
        results, ok, error = [], False, f"{type(exc).__name__}: {exc}"

    payload = {
        "provider": provider,
        "kind": kind,
        "query": query,
        "ok": ok,
        "results": results,
        "error": error,
        "elapsed": round(time.time() - started, 2),
        "log_id": None,
    }

    if conn is not None:
        cur = conn.execute(
            """
            INSERT INTO search_log
                (conversation_id, query, provider, ok, result_count, results_json, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                conversation_id,
                query,
                provider,
                1 if ok else 0,
                len(results),
                json.dumps(
                    [
                        {
                            "title": r.get("title", ""),
                            "url": r.get("url", ""),
                            "snippet": (r.get("snippet", "") or "")[:400],
                        }
                        for r in results
                    ]
                ),
                now_iso(),
            ),
        )
        payload["log_id"] = cur.lastrowid

    return payload


def last_search(conn, conversation_id: int):
    return conn.execute(
        "SELECT * FROM search_log WHERE conversation_id = ? ORDER BY id DESC LIMIT 1",
        (conversation_id,),
    ).fetchone()


def format_search_context(results: list[dict], provider: str) -> str:
    lines = [f"Search provider: {provider}", f"Results: {len(results)}"]
    for index, item in enumerate(results, 1):
        lines.append(
            f"\n[{index}] {item.get('title', 'Untitled')}\n"
            f"{item.get('snippet', '').strip()}\n"
            f"URL: {item.get('url', '')}"
        )
    return "\n".join(lines)


def format_source_footer(results: list[dict]) -> str:
    seen, sources = set(), []
    for item in results:
        url = item.get("url", "")
        if url and url not in seen:
            seen.add(url)
            sources.append(url)
    if not sources:
        return ""
    return "\n\nSources:\n" + "\n".join(f"- {url}" for url in sources)


# ---------------------------------------------------------------- live-search answers
WEATHER_HINTS = re.compile(
    r"\b(weather|forecast|temperature|how hot|how cold|raining|snowing|"
    r"humidity|windy|wind|chance of rain)\b", re.IGNORECASE)
NEWS_HINTS = re.compile(
    r"\b(latest news|headlines|breaking news|stock price|price of|"
    r"who won|game score|scores?)\b", re.IGNORECASE)
BARE_SEARCH = re.compile(
    r"^(?:please\s+)?(?:search|look up|google)"
    r"(?:\s+(?:the\s+)?(?:web|internet|online))?[\s.!?]*$", re.IGNORECASE)


def search_needs_query(text: str) -> bool:
    return bool(BARE_SEARCH.match(text.strip()))


def _saved_place(conn) -> str:
    row = saved_location(conn)
    if not row:
        return ""
    fact = row["fact"]
    for prefix in ("User lives in", "User is based in", "User is from",
                   "User is currently in", "User's location is"):
        if fact.lower().startswith(prefix.lower()):
            return fact[len(prefix):].strip(" .")
    return ""


def live_search_query(conn, text: str):
    """Return a search query for time-sensitive questions, else None."""
    t = " ".join(text.strip().split())
    if WEATHER_HINTS.search(t):
        query = re.sub(r"(?i)^(tell me|what is|what's|how is|check)\s+", "", t)
        query = query.strip(" ?.!")
        place = _saved_place(conn)
        if place and place.lower() not in query.lower():
            query = f"{query} {place}"
        return query
    if NEWS_HINTS.search(t):
        return t.strip(" ?.!")
    return None


def _forecast_lines(results, limit=6):
    found = []
    for item in results:
        for sentence in re.split(r"(?<=[.!?])\s+", item.get("snippet", "")):
            plain = " ".join(sentence.split())
            if not (20 < len(plain) < 240):
                continue
            if re.search(
                r"\b(tonight|today|tomorrow|high|low|forecast|temperature|"
                r"chance of|rain|snow|wind|humid|°)\b", plain, re.IGNORECASE
            ) and plain not in found:
                found.append(plain)
            if len(found) >= limit:
                return found
    return found


def compose_search_answer(query: str, provider: str, results: list) -> str:
    """Deterministic answer built only from what the search actually returned."""
    if not results:
        return f"{provider} returned no results for \"{query}\"."

    lines = [f'Search results for "{query}" \u2014 {provider}, {len(results)} source(s).', ""]

    if WEATHER_HINTS.search(query):
        details = _forecast_lines(results)
        if details:
            lines.append("Forecast details found in the results:")
            lines.extend(f"- {line}" for line in details)
            lines.append("")

    for index, item in enumerate(results[:5], 1):
        snippet = " ".join(item.get("snippet", "").split())
        lines.append(f"{index}. {item.get('title', 'Untitled')}")
        lines.append(f"   {item.get('url', '')}")
        if snippet:
            lines.append(f"   {snippet[:400]}")
        lines.append("")

    return "\n".join(lines).strip()


AUTHORITATIVE_DOMAINS = (
    "wikipedia.org", "britannica.com", "history.com", "reuters.com",
    "bbc.com", "bbc.co.uk", "nature.com", "science.org", "nasa.gov",
    "nih.gov", "who.int", "un.org", "si.edu", "loc.gov", "edu", "gov",
)

SEARCH_SYSTEM_PROMPT = (
    "You are AdaptiveLLM, a local research assistant.\n"
    "Answer the user's question using ONLY the numbered search results provided.\n"
    "Write 1 to 3 short paragraphs of plain prose.\n"
    "Rules:\n"
    "- Answer the question immediately; no preamble like 'Based on the results'.\n"
    "- Never include URLs or citations inside the answer.\n"
    "- Do not list the search results, and do not mention the words 'search results'.\n"
    "- Combine facts from several results; do not repeat the same point.\n"
    "- If the results disagree, say so briefly.\n"
    "- If the results do not contain the answer, say you could not find it.\n"
    "- Never invent facts, dates, or numbers that are not in the results."
)


def strip_urls(text: str) -> str:
    cleaned = re.sub(r"https?://\S+", "", text)
    cleaned = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", cleaned)
    return " ".join(cleaned.split()).replace(" ,", ",").strip()


def select_sources(results, limit: int = 5):
    seen = set()
    ranked = []
    for index, item in enumerate(results):
        url = (item.get("url") or "").strip()
        if not url or url in seen:
            continue
        seen.add(url)
        domain = urllib.parse.urlparse(url).netloc.lower()
        authoritative = any(domain.endswith(d) or d in domain for d in AUTHORITATIVE_DOMAINS)
        ranked.append((0 if authoritative else 1, index, item))
    ranked.sort(key=lambda row: (row[0], row[1]))
    return [item for _rank, _index, item in ranked[:limit]]


def format_sources(results, markdown: bool = True, limit: int = 5) -> str:
    sources = select_sources(results, limit)
    if not sources:
        return ""
    heading = "**Sources**" if markdown else "Sources"
    lines = ["", heading, ""]
    seen_titles = set()
    number = 0
    for item in sources:
        raw_title = (item.get("title") or "Untitled").split("\n")[0]
        title = " ".join(raw_title.split())
        title = title.split(" ...")[0].split(" | ")[0].strip(" -")
        if len(title) > 120:
            title = title[:117].rstrip() + "..."
        url = (item.get("url") or "").strip()
        key = (title.lower(), url)
        if key in seen_titles:
            continue
        seen_titles.add(key)
        number += 1
        lines.append(f"{number}. {title}")
        lines.append(f"   {url}")
        lines.append("")
    return "\n".join(lines).rstrip()


def _looks_unusable(answer: str, context: str) -> bool:
    text = answer.strip()
    if len(text) < 80 or len(text) > 1400:
        return True
    if re.search(
        r"(?i)\b(i (?:do not|don't) (?:have|know)|cannot|can't|unable to|"
        r"no (?:specific|relevant|reliable) (?:information|results)|"
        r"i could not find|i couldn't find)\b", text
    ):
        return True
    if re.search(r"(?m)^\s*(?:\d+[.)]|[-*])\s", text):
        return True  # lists are not allowed in the answer body
    if "**" in text or "Sources" in text:
        return True
    if re.search(r"(?i)search results?|keywords\)|\b\d\.\s", text):
        return True
    durations = set(
        re.findall(
            r"(?i)\b(?:\d+|one|two|three|four|five|six|seven|eight|nine|ten|"
            r"eleven|twelve)\s+(?:years?|months?|weeks?|days?)\b",
            text,
        )
    )
    if len(durations) > 1:
        return True
    numbers = set(re.findall(r"\b\d+(?:[.,]\d+)?%?", text))
    context_numbers = set(re.findall(r"\b\d+(?:[.,]\d+)?%?", context))
    if numbers - context_numbers:
        return True
    return False


def wikipedia_url_title(url: str) -> str | None:
    match = re.match(r"https?://([a-z]+)\.wikipedia\.org/wiki/(.+)$", url or "")
    if not match:
        return None
    return urllib.parse.unquote(match.group(2)).replace("_", " ")


def wikipedia_intro_answer(results) -> str:
    for item in select_sources(results, 5):
        title = wikipedia_url_title(item.get("url", ""))
        if not title:
            continue
        try:
            summary = wikipedia_summary(title)
        except Exception:
            continue
        extract = (summary.get("extract") or "").strip()
        if len(extract) < 80:
            continue
        sentences = re.split(r"(?<=[.!?])\s+", extract)
        text = " ".join(sentences[:2]).strip()
        text = re.sub(r"\[\d+\]", "", text)
        if len(text) >= 80:
            return text
    return ""


def _snippet_sentences(results):
    for index, item in enumerate(select_sources(results, 5)):
        for sentence in re.split(r"(?<=[.!?])\s+", item.get("snippet", "")):
            plain = " ".join(sentence.split())
            plain = re.sub(r"(?i)^\d+ (?:day|hour|minute)s? ago\s*[\u00b7-]\s*", "", plain)
            if not (60 < len(plain) < 320):
                continue
            if "\u00b7" in plain or plain[0].islower():
                continue
            if re.search(
                r"(?i)\b(read more|click here|cookie|subscribe|sign in|"
                r"advertisement|skip to|all rights reserved)\b", plain
            ):
                continue
            yield index, plain


def build_extractive_answer(query: str, results) -> str:
    """Compose a short paragraph from the best retrieved sentences."""
    words = {w for w in re.findall(r"[a-z]{4,}", query.lower())}
    scored = []
    seen = set()
    for index, sentence in _snippet_sentences(results):
        key = sentence.lower()
        if key in seen:
            continue
        seen.add(key)
        overlap = len(words & {w for w in re.findall(r"[a-z]{4,}", sentence.lower())})
        score = overlap * 2 + (2.5 if index == 0 else 1.0 if index == 1 else 0) - len(sentence) / 400
        scored.append((score, index, sentence))

    scored.sort(key=lambda row: row[0], reverse=True)
    chosen = []
    used_sources = set()
    for _score, index, sentence in scored:
        if index in used_sources and len(chosen) >= 2:
            continue
        chosen.append(sentence)
        used_sources.add(index)
        if len(chosen) >= 3:
            break

    if not chosen:
        return ""
    text = " ".join(chosen)
    text = re.sub(r"\s+", " ", text).strip()
    return text if text.endswith((".", "!", "?")) else text + "."


def _unverified_answer(query: str, error: str) -> str:
    """Search failed: answer from model knowledge, clearly labelled unverified."""
    intro = (
        "I could not complete a live search, so this answer is NOT verified "
        f"online (details: {error}).\n\n"
    )
    try:
        answer = MODEL.generate(
            [
                {"role": "system", "content": "Answer in one or two short plain paragraphs."},
                {"role": "user", "content": query},
            ],
            max_new_tokens=180,
            temperature=0.4,
        )
        answer = strip_urls(answer)
    except Exception:
        answer = ""
    if not answer:
        answer = "I could not retrieve sources or produce an answer for this question."
    return intro + answer


def answer_from_search(
    query: str, payload: dict, max_new_tokens: int = 280, markdown: bool = True
) -> str:
    """Answer-first synthesis with a Python-rendered Sources section."""
    results = payload.get("results", [])
    provider = payload.get("provider", "Search")

    recency = re.search(
        r"(?i)\b(latest|news|today|tonight|this (?:week|month|year)|current|"
        r"upcoming|recent|breaking)\b", query
    )

    if (not payload.get("ok") or not results) and payload.get("kind") == "web" and not recency:
        # web provider unavailable (rate limit / outage): try Wikipedia, but only
        # keep the fallback if the results are actually about the question
        wiki_query = re.sub(r"(?i)\bww2\b|\bwwii\b", "World War II", query)
        try:
            fallback = wikipedia_search(wiki_query, limit=5)
        except Exception:
            fallback = []
        stop = {"what", "when", "where", "which", "who", "whom", "how", "the", "and",
                "for", "was", "were", "is", "are", "did", "does", "long", "latest",
                "developments", "about", "with", "from", "that", "this"}
        query_terms = {
            w for w in re.findall(r"[a-z0-9]{3,}", wiki_query.lower()) if w not in stop
        }
        relevant = []
        for item in fallback:
            blob = (item.get("title", "") + " " + item.get("snippet", "")).lower()
            if query_terms and query_terms & set(re.findall(r"[a-z0-9]{3,}", blob)):
                relevant.append(item)
        if len(relevant) >= 2:
            payload = {
                "provider": "Wikipedia (fallback)",
                "kind": "wiki",
                "query": query,
                "ok": True,
                "results": relevant,
                "log_id": payload.get("log_id"),
            }
            results = relevant
            provider = payload["provider"]

    if not payload.get("ok"):
        return _unverified_answer(query, payload.get("error", "unknown error"))
    if not results:
        return (
            f"{provider} returned no results for \"{query}\", so there is no "
            "verified answer to give."
        )

    selected = select_sources(results, 5)
    context = format_search_context(selected, provider)
    messages = [
        {"role": "system", "content": SEARCH_SYSTEM_PROMPT},
        {
            "role": "user",
            "content": f"Question: {query}\n\nSEARCH RESULTS:\n{context}",
        },
    ]

    answer = wikipedia_intro_answer(selected)

    if not answer:
        try:
            answer = MODEL.generate(
                messages,
                max_new_tokens=max_new_tokens,
                temperature=0.35,
                top_p=0.9,
            )
            answer = strip_urls(answer)
            answer = apply_response_guards(answer, search_performed=True)
        except Exception as exc:
            log().info("search answer generation failed: %s", exc)
            answer = ""

        if _looks_unusable(answer, context):
            answer = build_extractive_answer(query, selected)

    if not answer:
        answer = (
            "I could not compose a reliable answer from the retrieved sources, "
            "so I am not giving an unverified one."
        )

    return answer.strip() + format_sources(selected, markdown=markdown)


def weather_report(place: str) -> str | None:
    """Live weather from wttr.in (free, no key). Returns None on failure."""
    if not place:
        return None
    try:
        data = get_json(
            "https://wttr.in/" + urllib.parse.quote(place),
            {"format": "j1"},
            timeout=15,
        )
        current = data["current_condition"][0]
        area = (data.get("nearest_area") or [{}])[0]
        city = (area.get("areaName") or [{"value": place}])[0]["value"]
        region = (area.get("region") or [{"value": ""}])[0]["value"]
        desc = current["weatherDesc"][0]["value"].strip()

        where = city + (f", {region}" if region else "")
        lines = [
            f"Weather for {where} (live from wttr.in):",
            f"Now ({current['observation_time']}): {current['temp_F']}\u00b0F / "
            f"{current['temp_C']}\u00b0C, {desc}, feels like "
            f"{current['FeelsLikeF']}\u00b0F, humidity {current['humidity']}%, "
            f"wind {current['windspeedMiles']} mph {current['winddir16Point']}.",
        ]

        days = data.get("weather", [])
        if days:
            today = days[0]
            lines.append(
                f"Today: high {today['maxtempF']}\u00b0F, low {today['mintempF']}\u00b0F."
            )
            for hour in today.get("hourly", []):
                if hour.get("time") in ("1800", "2100"):
                    lines.append(
                        f"{int(hour['time']) // 100:02d}:00: {hour['tempF']}\u00b0F, "
                        f"{hour['weatherDesc'][0]['value'].strip()}, "
                        f"rain {hour['chanceofrain']}%, "
                        f"wind {hour['windspeedMiles']} mph."
                    )
        return "\n".join(lines)
    except Exception as exc:
        log().info("weather lookup failed: %s", exc)
        return None


def weather_answer(conn, text: str) -> str | None:
    """Answer weather questions from the live service when a place is known."""
    if not WEATHER_HINTS.search(text):
        return None
    place = _saved_place(conn)
    if not place:
        match = re.search(r"\b(?:in|for)\s+([A-Za-z][A-Za-z .'\-]{2,40})[?.!]*$", text)
        if match:
            place = match.group(1).strip()
    if not place:
        return None
    report = weather_report(place)
    return report


# ---------------------------------------------------------------- guards
SEARCH_CLAIM_PATTERNS = [
    r"\bi (?:just )?searched (?:the )?(?:web|internet|online)\b",
    r"\bi (?:just )?looked (?:it|that|this) up (?:online|on the web)\b",
    r"\bi (?:ran|performed|did) a (?:web |internet )?search\b",
    r"\bmy (?:web |internet )?search (?:results|returned|found)\b",
    r"\bthe search results\b",
    r"\baccording to (?:my|the) search\b",
    r"\baccording to wikipedia\b",
    r"\bi found (?:online|on the web|on the internet)\b",
    r"\bi(?:'ll| will) (?:search|look that up)\b",
    r"\blet me (?:search|look that up)\b",
    r"\bi have (?:live )?(?:internet|web) access\b",
    r"\bi(?:'ve| have) searched\b",
    r"\bi (?:checked|looked at) wikipedia\b",
]

PERSONA_PATTERNS = [
    r"\bcustomer (?:service|support)\b",
    r"\bsupport (?:agent|team|desk|representative)\b",
    r"\b(?:our|my) (?:support )?(?:team|company|department)\b",
    r"\bwe (?:apologize|apologise)\b",
    r"\bwe(?:'re| are) experiencing (?:high|unusually high) (?:call )?volume\b",
    r"\byour (?:order|ticket|case|complaint|refund)\b",
    r"\b(?:ticket|case|reference|order) (?:number|id)\b",
    r"\b(?:i've|i have) (?:escalated|forwarded|opened a (?:ticket|case))\b",
    r"\bescalat(?:e|ed|ing) (?:this|it|your)\b",
    r"\b(?:business|working) days\b",
    r"\bthank you for (?:contacting|reaching out to)\b",
    r"\baccount (?:manager|number)\b",
    r"\b(?:our|the) (?:service|support) hours\b",
    r"\bplease (?:hold|allow \d+ ?(?:to|-)? ?\d+)\b",
]

SEARCH_DENIAL = (
    "No web search ran for that reply, so I can't be quoting results. "
    "Use a search request or the Search panel and Python will run a real one."
)

PERSONA_DENIAL = (
    "I'm a local assistant running on this PC - there is no support desk, "
    "order system, or ticket queue behind me. Ask me something I can actually answer."
)


def split_sentences(text: str) -> list[str]:
    parts = re.split(r"(?<=[.!?])\s+|\n+", text)
    return [part.strip() for part in parts if part.strip()]


def drop_sentences(text: str, patterns: list[str]):
    kept, dropped = [], 0
    for sentence in split_sentences(text):
        if any(re.search(p, sentence, re.IGNORECASE) for p in patterns):
            dropped += 1
            continue
        kept.append(sentence)
    return " ".join(kept).strip(), dropped


def apply_response_guards(answer: str, search_performed: bool = False) -> str:
    notes = []
    if not search_performed:
        answer, dropped = drop_sentences(answer, SEARCH_CLAIM_PATTERNS)
        if dropped:
            notes.append("(No web search was run for that reply.)")

    answer, dropped = drop_sentences(answer, PERSONA_PATTERNS)
    if dropped:
        if len(answer.split()) < 5:
            return PERSONA_DENIAL
        notes.append("(There is no support team, order system, or ticket queue here.)")

    if not answer:
        return "I couldn't produce a usable answer." if search_performed else SEARCH_DENIAL

    if notes:
        answer = answer + "\n" + " ".join(notes)
    return answer


RESET_PATTERNS = [
    r"^(?:bot[,\s]*)?reset(?:"
    r"\s+(?:yourself|the\s+(?:conversation|chat|history)|conversation|chat|history))?[\s.!?]*$",
    r"^(?:please\s+)?(?:reset|clear)\s+(?:the\s+)?(?:conversation|chat|history)[\s.!?]*$",
    r"^(?:start|begin)\s+over[\s.!?]*$",
    r"^(?:forget|clear)\s+(?:our\s+)?(?:conversation|chat\s+history)[\s.!?]*$",
]

SUPPORT_PATTERNS = [
    r"^(?:can|could|may)\s+i\s+(?:speak|talk)\s+(?:to|with)\s+"
    r"(?:a\s+)?(?:human|person|agent|representative|support)\b",
    r"^(?:i\s+need|i\s+want)\s+(?:a\s+)?"
    r"(?:human|real\s+person|customer\s+support|support\s+agent)\b",
    r"^(?:open|create|start)\s+(?:a\s+)?(?:ticket|case|support\s+request)\b",
    r"^(?:transfer|connect)\s+me\s+(?:to|with)\b",
]


def is_reset_request(text: str) -> bool:
    return any(re.match(p, text.strip(), re.IGNORECASE) for p in RESET_PATTERNS)


def support_redirect(text: str) -> str | None:
    if any(re.match(p, text.strip(), re.IGNORECASE) for p in SUPPORT_PATTERNS):
        return (
            "There's no support desk here - I'm a local model running on this PC. "
            "I can answer questions, search Wikipedia or the web, and remember "
            "facts you save."
        )
    return None


# ---------------------------------------------------------------- natural-language search
def parse_search_request(text: str):
    text = text.strip()
    patterns = [
        (r"^/wiki\s+(.+)$", "wiki"),
        (r"^/search\s+(.+)$", "web"),
        (r"^(?:please\s+)?(?:search|look up|find)\s+(?:on\s+)?wikipedia"
         r"(?:\s+for)?\s+(.+)$", "wiki"),
        (r"^(?:please\s+)?(?:search|look up)\s+(?:the\s+)?(?:web|internet|online)"
         r"(?:\s+for)?\s+(.+)$", "web"),
        (r"^(?:please\s+)?search\s+for\s+(.+)$", "web"),
    ]
    for pattern, kind in patterns:
        match = re.match(pattern, text, re.IGNORECASE)
        if match:
            return kind, match.group(1).strip()
    return None


# ---------------------------------------------------------------- capability answers
def answer_about_capabilities(user_text: str) -> str | None:
    q = normalize_question(user_text)

    if q in {
        "can you search", "can you search online", "can you search the internet",
        "can you browse", "can you browse the internet", "do you have internet access",
        "do you have internet", "are you able to search", "can you use google",
        "can you access wikipedia", "can you search wikipedia",
    }:
        return (
            "Yes. I can run live Wikipedia searches and general web searches "
            "through Python. Actual availability depends on your internet "
            "connection and the search provider."
        )

    if q in {
        "what can you do", "what can you help with", "what areas can you help with",
        "what are your capabilities", "what are you capable of",
    }:
        return (
            "I can answer general knowledge questions, explain subjects, write, "
            "brainstorm, help with programming, and use saved local memories. "
            "I can run live Wikipedia and web searches through Python, and I can "
            "remember facts you ask me to save. I cannot operate your Windows "
            "desktop or act outside this application."
        )

    return None


# ---------------------------------------------------------------- prompt building
def prompt_token_count(tokenizer, messages: list[dict]) -> int:
    text = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    return len(tokenizer(text, add_special_tokens=False)["input_ids"])


def truncate_tokens(tokenizer, text: str, max_tokens: int) -> str:
    ids = tokenizer(text, add_special_tokens=False)["input_ids"]
    if len(ids) <= max_tokens:
        return text
    return tokenizer.decode(ids[:max_tokens], skip_special_tokens=True)


SYSTEM_PROMPT = """
You are AdaptiveLLM, a local AI assistant.

YOUR CAPABILITIES:

- Answer questions using your trained knowledge.
- Hold conversations.
- Use saved user memories supplied in the prompt.
- Use conversation history supplied in the prompt.
- Search Wikipedia through a Python tool.
- Search the general web through a Python tool.

IMPORTANT INTERNET SEARCH RULES:

The Python program performs actual internet searches.
You do not perform searches by yourself.

When retrieved search results are supplied:
- Use those results to answer the question.
- Distinguish retrieved information from existing knowledge.
- Do not invent facts, sources, or URLs.
- Do not claim to have searched additional websites.
- Admit when the results do not contain an answer.

When search results are not supplied:
- Do not pretend that a live search occurred.
- Do not invent sources or citations.
- Answer using your existing knowledge.
- Be honest when information may be outdated.

IMPORTANT BEHAVIOR:

- Answer the actual question.
- Be direct, clear, and conversational.
- Avoid unnecessary repetition.
- Do not invent personal facts.
- Do not pretend to perform operations.
- If you do not know something, say so.
"""


LENGTH_HINTS = {
    "short": "one or two sentences",
    "balanced": "two to four short paragraphs",
    "detailed": "as much detail as the question needs",
}


def build_scope_prompt(settings: dict | None = None) -> str:
    """Turn the editable Model Scope settings into the system prompt text."""
    scope = (settings or load_settings())["scope"]
    lines = ["MODEL PURPOSE:", scope["purpose"].strip() or "You are AdaptiveLLM."]

    if scope["knowledge"].strip():
        lines += ["", "KNOWLEDGE SCOPE (subjects you are meant to cover):",
                  scope["knowledge"].strip()]

    if scope["behavior"].strip():
        lines += ["", "BEHAVIOR:", scope["behavior"].strip()]

    if scope["restrictions"].strip():
        lines += ["", "RESTRICTIONS AND BOUNDARIES:", scope["restrictions"].strip()]

    responses = scope["responses"]
    lines += [
        "",
        "RESPONSE PREFERENCES:",
        f"- Length: {LENGTH_HINTS.get(responses['length'], LENGTH_HINTS['balanced'])}",
        f"- Tone: {responses['tone']}",
        f"- Format: {responses['format']}",
    ]

    tools = scope["tools"]
    lines += [
        "",
        "TOOL ACCESS (enforced by the application):",
        f"- Web search: {'allowed' if tools['web_search'] else 'disabled'}",
        f"- Wikipedia: {'allowed' if tools['wikipedia'] else 'disabled'}",
        f"- Persistent memory: {'allowed' if tools['memory'] else 'disabled'}",
        f"- LoRA training: {'allowed (user-initiated only)' if tools['training'] else 'disabled'}",
    ]

    if scope["custom"].strip():
        lines += ["", "CUSTOM INSTRUCTIONS:", scope["custom"].strip()]

    return "\n".join(lines)


def system_prompt_text(settings: dict | None = None) -> str:
    return (
        build_scope_prompt(settings)
        + "\n\nOPERATIONAL RULES (always apply):\n"
        + SYSTEM_PROMPT.strip()
    )


def build_prompt_messages(
    conn,
    conversation_id: int,
    user_text: str,
    tokenizer,
    max_new_tokens: int = 300,
    extra_context: str | None = None,
    history_limit: int = 10,
) -> list[dict]:
    settings = load_settings()
    budget = max(512, CONTEXT_LIMIT - max_new_tokens - PROMPT_RESERVE)

    memory_text = "- No saved facts."
    if settings["memory"]["retrieval"] and settings["scope"]["tools"]["memory"]:
        rows = list_memories(conn)[:25]
        if rows:
            memory_text = "\n".join(f"- {r['fact']}" for r in rows)
            memory_text = truncate_tokens(tokenizer, memory_text, max(64, budget // 4))

    if extra_context:
        extra_context = truncate_tokens(tokenizer, extra_context, max(128, budget // 2))

    def system_text(context):
        text = system_prompt_text(settings) + "\n\nSAVED USER MEMORIES:\n" + memory_text
        if context:
            text += (
                "\n\nLIVE SEARCH RESULTS RETRIEVED BY PYTHON:\n"
                + context
                + "\n\nUse these results to answer the current question. "
                "Do not invent additional sources."
            )
        return text

    messages = [{"role": "system", "content": system_text(extra_context)}]

    def total(candidate):
        return prompt_token_count(tokenizer, candidate)

    while extra_context and total(
        messages + [{"role": "user", "content": user_text}]
    ) > budget:
        extra_context = extra_context[: int(len(extra_context) * 0.7)]
        messages[0]["content"] = system_text(extra_context)

    if total(messages + [{"role": "user", "content": user_text}]) > budget:
        room = budget - total(messages) - 32
        user_text = truncate_tokens(tokenizer, user_text, max(32, room))

    kept: list[dict] = []
    for item in recent_history(conn, conversation_id, history_limit):
        candidate = [item] + kept
        if total(messages + candidate + [{"role": "user", "content": user_text}]) <= budget:
            kept = candidate
        else:
            break

    messages += kept
    messages.append({"role": "user", "content": user_text})
    return messages


# ---------------------------------------------------------------- model manager
class _StopOnEvent:
    """StoppingCriteria-compatible cooperative cancellation."""

    def __init__(self, event: threading.Event):
        self.event = event

    def __call__(self, input_ids, scores, **kwargs):
        return self.event.is_set()


class ModelManager:
    """Single model instance shared by the UI and CLI."""

    def __init__(self):
        self._model = None
        self._tokenizer = None
        self._lock = threading.RLock()
        self._stop = threading.Event()
        self.status = "unloaded"  # unloaded | loading | ready | error | generating
        self.model_name = DEFAULT_MODEL
        self.error = None
        self.params_millions = None
        self.device = "cpu"
        self.adapter_loaded = False
        self.load_seconds = None

    # -- loading -------------------------------------------------
    def resolve_model(self, name: str) -> str:
        candidate = Path(name)
        if candidate.exists():
            return str(candidate)
        for base in (
            USER_ROOT / "models" / name,
            PROJECT_DIR / name,
            PROJECT_DIR / "models" / name,
        ):
            if base.exists():
                return str(base)
        if getattr(sys, "frozen", False):
            exe_dir = Path(sys.executable).resolve().parent
            for base in (exe_dir / "model", exe_dir / "models", exe_dir / name):
                if base.exists():
                    return str(base)
        return name  # assume a Hugging Face hub id

    def load(self, name: str | None = None, progress=None) -> dict:
        with self._lock:
            if self.status in ("loading", "generating"):
                raise RuntimeError("Model is busy")
            self.status = "loading"
            self.error = None
            started = time.time()
            try:
                import torch
                from transformers import AutoModelForCausalLM, AutoTokenizer

                name = name or load_settings()["model"]["name"]
                path = self.resolve_model(name)
                if progress:
                    progress(f"Loading tokenizer from {path}")
                tokenizer = AutoTokenizer.from_pretrained(path)
                if progress:
                    progress("Loading weights (cached files)")
                model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.float32)

                adapter_config = ADAPTER_DIR / "adapter_config.json"
                self.adapter_loaded = False
                if adapter_config.exists():
                    try:
                        from peft import PeftModel

                        model = PeftModel.from_pretrained(model, str(ADAPTER_DIR))
                        self.adapter_loaded = True
                    except Exception as exc:
                        log().warning("adapter load failed: %s", exc)

                model.eval()
                if tokenizer.pad_token_id is None:
                    tokenizer.pad_token = tokenizer.eos_token

                self._model, self._tokenizer = model, tokenizer
                self.model_name = name
                self.params_millions = sum(p.numel() for p in model.parameters()) / 1e6
                self.device = str(next(model.parameters()).device)
                self.load_seconds = round(time.time() - started, 1)
                self.status = "ready"
                log().info("model %s loaded in %.1fs", name, self.load_seconds)
                return self.info()
            except Exception as exc:
                self.status = "error"
                self.error = f"{type(exc).__name__}: {exc}"
                log().exception("model load failed")
                raise

    def unload(self) -> None:
        with self._lock:
            self._model = None
            self._tokenizer = None
            self.status = "unloaded"
            self.params_millions = None
            self.adapter_loaded = False

    # -- generation ----------------------------------------------
    def stop(self) -> None:
        self._stop.set()

    @property
    def tokenizer(self):
        return self._tokenizer

    @property
    def is_ready(self) -> bool:
        return self._model is not None and self._tokenizer is not None

    def generate(
        self,
        messages: list[dict],
        max_new_tokens: int | None = None,
        temperature: float | None = None,
        top_p: float | None = None,
        repetition_penalty: float | None = None,
    ) -> str:
        with self._lock:
            if not self.is_ready:
                raise RuntimeError("Model is not loaded")
            import torch

            settings = load_settings()["model"]
            max_new_tokens = int(max_new_tokens or settings["max_new_tokens"])
            temperature = settings["temperature"] if temperature is None else temperature
            top_p = settings["top_p"] if top_p is None else top_p
            repetition_penalty = (
                settings["repetition_penalty"]
                if repetition_penalty is None
                else repetition_penalty
            )

            previous_status = self.status
            self.status = "generating"
            self._stop.clear()

            try:
                text = self._tokenizer.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=True
                )
                enc = self._tokenizer(text, return_tensors="pt")
                options = {
                    "max_new_tokens": max_new_tokens,
                    "pad_token_id": self._tokenizer.pad_token_id,
                    "eos_token_id": self._tokenizer.eos_token_id,
                    "repetition_penalty": repetition_penalty,
                    "no_repeat_ngram_size": 3,
                }
                if temperature and temperature > 0:
                    options.update(
                        do_sample=True,
                        temperature=max(0.05, temperature),
                        top_p=top_p,
                    )
                else:
                    options.update(do_sample=False)

                with torch.inference_mode():
                    try:
                        output = self._model.generate(
                            **enc,
                            stopping_criteria=[_StopOnEvent(self._stop)],
                            **options,
                        )
                    except TypeError:  # older/newer API without StoppingCriteria
                        output = self._model.generate(**enc, **options)

                generated = output[0][enc["input_ids"].shape[1]:]
                return self._tokenizer.decode(
                    generated, skip_special_tokens=True
                ).strip()
            finally:
                self.status = previous_status if previous_status == "ready" else "ready"

    def info(self) -> dict:
        return {
            "status": self.status,
            "model": self.model_name,
            "params_millions": self.params_millions,
            "device": self.device,
            "adapter_loaded": self.adapter_loaded,
            "load_seconds": self.load_seconds,
            "error": self.error,
        }


MODEL = ModelManager()


# ---------------------------------------------------------------- training data
def list_training_examples(conn, search: str = "") -> list[sqlite3.Row]:
    if search:
        return conn.execute(
            "SELECT * FROM training_examples WHERE question LIKE ? OR answer LIKE ? ORDER BY id",
            (f"%{search}%", f"%{search}%"),
        ).fetchall()
    return conn.execute("SELECT * FROM training_examples ORDER BY id").fetchall()


def add_training_example(conn, question: str, answer: str) -> int:
    question, answer = question.strip(), answer.strip()
    if not question or not answer:
        raise ValueError("Both a question and an answer are required")
    cur = conn.execute(
        "INSERT INTO training_examples (question, answer, created_at) VALUES (?, ?, ?)",
        (question, answer, now_iso()),
    )
    return int(cur.lastrowid)


def update_training_example(conn, example_id: int, question: str, answer: str) -> None:
    conn.execute(
        "UPDATE training_examples SET question = ?, answer = ? WHERE id = ?",
        (question.strip(), answer.strip(), example_id),
    )


def delete_training_example(conn, example_id: int) -> int:
    return conn.execute(
        "DELETE FROM training_examples WHERE id = ?", (example_id,)
    ).rowcount


def export_training_data(conn) -> int:
    rows = conn.execute(
        "SELECT question, answer FROM training_examples ORDER BY id"
    ).fetchall()
    TRAINING_PATH.parent.mkdir(parents=True, exist_ok=True)
    with TRAINING_PATH.open("w", encoding="utf-8") as fh:
        for row in rows:
            record = {
                "messages": [
                    {"role": "user", "content": row["question"]},
                    {"role": "assistant", "content": row["answer"]},
                ]
            }
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")
    return len(rows)


def adapter_info() -> dict:
    config = ADAPTER_DIR / "adapter_config.json"
    size = 0
    if ADAPTER_DIR.exists():
        size = sum(p.stat().st_size for p in ADAPTER_DIR.rglob("*") if p.is_file())
    return {
        "exists": config.exists(),
        "path": str(ADAPTER_DIR),
        "size_mb": round(size / 1e6, 1),
        "loaded": MODEL.adapter_loaded,
    }


def backup_adapter() -> Path | None:
    if not ADAPTER_DIR.exists():
        return None
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    target = BACKUP_DIR / f"adapter-{stamp}"
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(ADAPTER_DIR, target)
    log().info("adapter backed up to %s", target)
    return target


# ---------------------------------------------------------------- diagnostics
def internet_available(timeout: float = 1.5) -> bool:
    try:
        with socket.create_connection(("1.1.1.1", 53), timeout=timeout):
            return True
    except OSError:
        return False


def database_stats() -> dict:
    with db() as conn:
        return {
            "path": str(DB_PATH),
            "memories": conn.execute("SELECT COUNT(*) FROM memories").fetchone()[0],
            "messages": conn.execute("SELECT COUNT(*) FROM messages").fetchone()[0],
            "conversations": conn.execute("SELECT COUNT(*) FROM conversations").fetchone()[0],
            "training_examples": conn.execute(
                "SELECT COUNT(*) FROM training_examples"
            ).fetchone()[0],
            "integrity": conn.execute("PRAGMA integrity_check").fetchone()[0],
        }
