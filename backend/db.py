import sqlite3
from datetime import datetime
from typing import Dict, List, Optional

DB_PATH = "finadvise.db"


def get_conn() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db() -> None:
    with get_conn() as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS profiles (
                session_id TEXT PRIMARY KEY,
                age TEXT,
                income TEXT,
                goals TEXT,
                risk_tolerance TEXT,
                updated_at TEXT
            )
        """)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS expenses (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT NOT NULL,
                category TEXT NOT NULL,
                amount REAL NOT NULL,
                description TEXT,
                created_at TEXT NOT NULL
            )
        """)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT NOT NULL,
                role TEXT NOT NULL,
                content TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
        """)
        conn.commit()


# === PROFILE ===
def get_profile(session_id: str) -> Dict[str, str]:
    with get_conn() as conn:
        row = conn.execute(
            "SELECT age, income, goals, risk_tolerance FROM profiles WHERE session_id = ?",
            (session_id,),
        ).fetchone()
    if not row:
        return {}
    return {k: v for k, v in dict(row).items() if v is not None}


def upsert_profile(session_id: str, updates: Dict[str, Optional[str]]) -> Dict[str, str]:
    current = get_profile(session_id)
    for k in ("age", "income", "goals", "risk_tolerance"):
        if updates.get(k):
            current[k] = str(updates[k])

    with get_conn() as conn:
        conn.execute("""
            INSERT INTO profiles (session_id, age, income, goals, risk_tolerance, updated_at)
            VALUES (?, ?, ?, ?, ?, ?)
            ON CONFLICT(session_id) DO UPDATE SET
                age = excluded.age,
                income = excluded.income,
                goals = excluded.goals,
                risk_tolerance = excluded.risk_tolerance,
                updated_at = excluded.updated_at
        """, (
            session_id,
            current.get("age"),
            current.get("income"),
            current.get("goals"),
            current.get("risk_tolerance"),
            datetime.utcnow().isoformat(),
        ))
        conn.commit()
    return current


# === EXPENSES & BUDGET ===
def add_expense(session_id: str, category: str, amount: float, description: str = "") -> int:
    with get_conn() as conn:
        cur = conn.execute(
            """
            INSERT INTO expenses (session_id, category, amount, description, created_at)
            VALUES (?, ?, ?, ?, ?)
            """,
            (session_id, category.lower().strip(), round(float(amount), 2), description.strip(), datetime.utcnow().isoformat()),
        )
        conn.commit()
        return cur.lastrowid


def get_expenses(session_id: str, limit: int = 20) -> List[Dict]:
    with get_conn() as conn:
        rows = conn.execute(
            "SELECT id, category, amount, description, created_at FROM expenses WHERE session_id = ? ORDER BY id DESC LIMIT ?",
            (session_id, limit),
        ).fetchall()
    return [dict(r) for r in rows]


def get_budget_summary(session_id: str) -> Dict:
    with get_conn() as conn:
        rows = conn.execute(
            """
            SELECT category, ROUND(SUM(amount), 2) AS total
            FROM expenses
            WHERE session_id = ?
            GROUP BY category
            ORDER BY total DESC
            """,
            (session_id,),
        ).fetchall()
    breakdown = {r["category"]: r["total"] for r in rows}
    return {
        "categories": breakdown,
        "total_spent": round(sum(breakdown.values()), 2),
    }


# === CONVERSATION HISTORY ===
def add_message(session_id: str, role: str, content: str) -> None:
    with get_conn() as conn:
        conn.execute(
            "INSERT INTO messages (session_id, role, content, created_at) VALUES (?, ?, ?, ?)",
            (session_id, role, content, datetime.utcnow().isoformat()),
        )
        conn.commit()


def get_recent_messages(session_id: str, limit: int = 6) -> List[Dict[str, str]]:
    with get_conn() as conn:
        rows = conn.execute(
            "SELECT role, content FROM messages WHERE session_id = ? ORDER BY id DESC LIMIT ?",
            (session_id, limit),
        ).fetchall()
    return [dict(r) for r in reversed(rows)]