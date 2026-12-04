"""Saves every ticket, every decision and every change in one SQLite file."""
import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone

from router import PERSON, TEAM_NAMES, route

BOXES = TEAM_NAMES + [PERSON]
STATUSES = ["Open", "In progress", "Solved"]
PAGE = 12
MAX_MESSAGE, MAX_IMPORT = 1000, 2000
SCHEMA = """
CREATE TABLE IF NOT EXISTS tickets (
  id INTEGER PRIMARY KEY AUTOINCREMENT, created TEXT NOT NULL, customer TEXT NOT NULL, message TEXT NOT NULL,
  team TEXT NOT NULL, status TEXT NOT NULL, urgent INTEGER NOT NULL,
  model_team TEXT NOT NULL, best_guess TEXT NOT NULL, confidence REAL NOT NULL, topics TEXT NOT NULL, sample INTEGER NOT NULL);
CREATE TABLE IF NOT EXISTS history (
  id INTEGER PRIMARY KEY, ticket INTEGER NOT NULL REFERENCES tickets(id) ON DELETE CASCADE, at TEXT NOT NULL, what TEXT NOT NULL);
CREATE INDEX IF NOT EXISTS history_ticket ON history(ticket);
"""


def stamp(t=None):
    return (t or datetime.now(timezone.utc)).astimezone(timezone.utc).isoformat(timespec="seconds")


class Store:
    def __init__(self, path):
        self.path = str(path)
        with self.db() as db:
            db.executescript(SCHEMA)

    @contextmanager
    def db(self):
        db = sqlite3.connect(self.path, timeout=10)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA foreign_keys = ON")
        try:
            with db:            # commits, or undoes everything after an error
                yield db
        finally:
            db.close()

    def add(self, items, sample=False):
        """items: dicts with message, and optionally customer, created and status. Returns the new tickets."""
        items = [{**i, "message": " ".join(str(i.get("message") or "").split())[:MAX_MESSAGE]} for i in items]
        items = [i for i in items if i["message"]]
        ids = []
        results = route([i["message"] for i in items])      # before the database is locked
        with self.db() as db:
            for item, r in zip(items, results):
                at = item.get("created") or stamp()
                topics = [[name.replace("_", " ").strip("?"), round(p, 4)] for name, p in r["intents"]]
                ticket = db.execute(
                    "INSERT INTO tickets (created, customer, message, team, status, urgent, model_team, best_guess, confidence, topics, sample) "
                    "VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                    (at, str(item.get("customer") or "").strip()[:80], item["message"], r["team"], item.get("status", "Open"), r["urgent"],
                     r["team"], r["best_guess"], r["confidence"], json.dumps(topics), sample)).lastrowid
                first = f"The model was not sure ({r['confidence']:.0%}). A person decides." if r["team"] == PERSON \
                    else f"The model sent it to {r['team']} ({r['confidence']:.0%} sure)."
                db.execute("INSERT INTO history (ticket, at, what) VALUES (?,?,?)", (ticket, at, first))
                ids.append(ticket)
        return [self.get(i) for i in ids[:50]], len(ids)

    def get(self, ticket):
        with self.db() as db:
            row = db.execute("SELECT * FROM tickets WHERE id = ?", (ticket,)).fetchone()
            if row is None:
                return None
            history = db.execute("SELECT at, what FROM history WHERE ticket = ? ORDER BY id", (ticket,)).fetchall()
        return {**dict(row), "topics": json.loads(row["topics"]), "history": [dict(h) for h in history]}

    def change(self, ticket, team=None, status=None, note=None):
        if team is not None and team not in BOXES:
            raise ValueError("Unknown team")
        if status is not None and status not in STATUSES:
            raise ValueError("Unknown status")
        with self.db() as db:
            old = db.execute("SELECT team, status FROM tickets WHERE id = ?", (ticket,)).fetchone()
            if old is None:
                return None
            log = []
            if team and team != old["team"]:
                log.append(f"Moved from {old['team']} to {team}.")
            if status and status != old["status"]:
                log.append(f"Status: {old['status']} to {status}.")
            if note and note.strip():
                log.append("Note: " + note.strip()[:500])
            db.execute("UPDATE tickets SET team = ?, status = ? WHERE id = ?", (team or old["team"], status or old["status"], ticket))
            db.executemany("INSERT INTO history (ticket, at, what) VALUES (?,?,?)", [(ticket, stamp(), what) for what in log])
        return self.get(ticket)

    def delete(self, ticket):
        with self.db() as db:
            return db.execute("DELETE FROM tickets WHERE id = ?", (ticket,)).rowcount

    def clear_samples(self):
        with self.db() as db:
            return db.execute("DELETE FROM tickets WHERE sample = 1").rowcount

    @staticmethod
    def _where(team="", status="", urgent="", q=""):
        parts, values = [], []
        for column, value in (("team", team), ("status", status)):
            if value:
                parts.append(f"{column} = ?")
                values.append(value)
        if urgent:
            parts.append("urgent = 1")
        if q.strip():
            text = q.strip()
            like = "%" + text.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_") + "%"
            parts.append("(message LIKE ? ESCAPE '\\' OR customer LIKE ? ESCAPE '\\' OR printf('T-%04d', id) = ?)")
            values += [like, like, text.upper()]
        return (" WHERE " + " AND ".join(parts) if parts else ""), values

    def find(self, page=1, **filters):
        where, values = self._where(**filters)
        with self.db() as db:
            total = db.execute("SELECT COUNT(*) FROM tickets" + where, values).fetchone()[0]
            pages = max(1, -(-total // PAGE))
            page = min(max(1, page), pages)
            rows = db.execute("SELECT id, created, customer, message, team, status, urgent, confidence, sample FROM tickets" + where +
                              " ORDER BY (urgent = 1 AND status <> 'Solved') DESC, created DESC, id DESC LIMIT ? OFFSET ?",
                              values + [PAGE, (page - 1) * PAGE]).fetchall()
        return {"total": total, "page": page, "pages": pages, "rows": [dict(r) for r in rows]}

    def export(self, **filters):
        where, values = self._where(**filters)
        with self.db() as db:
            return [dict(r) for r in db.execute(
                "SELECT printf('T-%04d', id) AS ticket, created, customer, message, team, status, urgent, model_team, best_guess, "
                "round(confidence, 3) AS confidence, sample FROM tickets" + where + " ORDER BY id", values)]

    def summary(self, days=14):
        today = datetime.now().date()
        with self.db() as db:
            one = lambda sql, *v: db.execute("SELECT COUNT(*) FROM tickets WHERE " + sql, v).fetchone()[0]
            boxes = {b: {"waiting": 0, "urgent": 0} for b in BOXES}
            for r in db.execute("SELECT team, COUNT(*) n, SUM(urgent) u FROM tickets WHERE status <> 'Solved' GROUP BY team"):
                boxes[r["team"]] = {"waiting": r["n"], "urgent": r["u"]}
            per_day = {r["d"]: r["n"] for r in db.execute("SELECT date(created, 'localtime') d, COUNT(*) n FROM tickets GROUP BY d")}
            routed = one("model_team <> ?", PERSON)
            return {"total": one("1"), "waiting": one("status <> 'Solved'"), "urgent": one("status <> 'Solved' AND urgent = 1"),
                    "person": one("status <> 'Solved' AND team = ?", PERSON), "solved": one("status = 'Solved'"), "sample": one("sample = 1"),
                    "routed": routed, "moved": one("model_team <> ? AND team <> model_team", PERSON), "boxes": boxes,
                    "days": [{"day": str(d), "n": per_day.get(str(d), 0)} for d in (today - timedelta(days=k) for k in range(days - 1, -1, -1))]}
