"""The Sorting Room: dashboard and saved records for the Support Ticket Router.

    python dashboard/server.py            then open http://127.0.0.1:8510
Only this computer can open it. It has no login, so do not put it on the internet like this.
"""
import argparse
import csv
import io
import json
import random
import re
import sys
from datetime import datetime, timedelta, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from store import BOXES, MAX_IMPORT, STATUSES, Store, stamp  # noqa: E402

MAX_BODY = 3_000_000


def sample_items(count=90):
    """Real customer messages from the Banking77 test set. Customer numbers, dates and statuses are made up."""
    with open(HERE.parent / "data" / "test.csv", encoding="utf-8", newline="") as f:
        texts = [r["text"] for r in csv.DictReader(f)]
    rng = random.Random()
    now, items = datetime.now(timezone.utc), []
    for text in rng.sample(texts, count):
        age = rng.uniform(0.02, 13) ** 1.0
        status = rng.choices(STATUSES, [2, 3, 15] if age > 3 else [6, 3, 3])[0]
        items.append({"message": text, "customer": f"Customer {rng.randint(100, 999)}", "created": stamp(now - timedelta(days=age)), "status": status})
    return sorted(items, key=lambda i: i["created"])


def read_csv(text):
    rows = list(csv.DictReader(io.StringIO(text.lstrip("﻿"))))
    names = {str(k).strip().lower(): k for k in (rows[0] if rows else {}) if k}
    column = next((names[n] for n in ("message", "text", "comment", "description") if n in names), None)
    if not column:
        raise ValueError('The CSV needs a column called "message".')
    if len(rows) > MAX_IMPORT:
        raise ValueError(f"The file has {len(rows):,} rows. The limit is {MAX_IMPORT:,}.")
    customer = next((names[n] for n in ("customer", "name") if n in names), None)
    return [{"message": r[column], "customer": r[customer] if customer else ""} for r in rows]


def to_csv(rows):
    out = io.StringIO()
    writer = csv.writer(out)
    if rows:
        writer.writerow(rows[0])
    # A message that starts with = + - @ would be a formula in Excel
    writer.writerows([["'" + v if isinstance(v, str) and v[:1] in "=+-@\t\r" and v else v for v in r.values()] for r in rows])
    return out.getvalue().encode("utf-8-sig")


def make_handler(store, port):
    class Handler(BaseHTTPRequestHandler):
        def send(self, code, body, kind="application/json; charset=utf-8", **headers):
            body = body if isinstance(body, bytes) else json.dumps(body, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            for k, v in {"Content-Type": kind, "Content-Length": str(len(body)), "Cache-Control": "no-store",
                         "X-Content-Type-Options": "nosniff", **{k.replace("_", "-"): v for k, v in headers.items()}}.items():
                self.send_header(k, v)
            self.end_headers()
            self.wfile.write(body)

        def allowed(self):
            # Other websites in the browser must not be able to read or change the tickets
            hosts = (f"127.0.0.1:{port}", f"localhost:{port}")
            origin = self.headers.get("Origin")
            return self.headers.get("Host") in hosts and (origin is None or origin in [f"http://{h}" for h in hosts])

        def run(self, work):
            if not self.allowed():
                return self.send(403, {"error": "Not allowed"})
            try:
                work()
            except ValueError as error:
                self.send(400, {"error": str(error)})
            except (ConnectionError, TimeoutError):
                pass
            except Exception as error:
                print("ERROR", type(error).__name__, error, file=sys.stderr, flush=True)
                self.send(500, {"error": "Something went wrong. Look at the server window."})

        def do_GET(self):
            self.run(self.get)

        def do_POST(self):
            self.run(self.post)

        def get(self):
            url = urlsplit(self.path)
            query = {k: v[0] for k, v in parse_qs(url.query).items()}
            filters = {k: query.get(k, "") for k in ("team", "status", "urgent", "q")}
            if url.path == "/":
                return self.send(200, (HERE / "index.html").read_bytes(), "text/html; charset=utf-8")
            if url.path == "/api/summary":
                return self.send(200, store.summary())
            if url.path == "/api/tickets":
                page = query.get("page", "1")
                return self.send(200, store.find(page=int(page) if page.isdecimal() else 1, **filters))
            if url.path == "/api/export.csv":
                return self.send(200, to_csv(store.export(**filters)), "text/csv; charset=utf-8", Content_Disposition='attachment; filename="tickets.csv"')
            if m := re.fullmatch(r"/api/tickets/(\d{1,12})", url.path):
                ticket = store.get(int(m[1]))
                return self.send(200, ticket) if ticket else self.send(404, {"error": "This ticket does not exist."})
            self.send(404, {"error": "Not found"})

        def post(self):
            length = int(self.headers.get("Content-Length") or 0)
            if length > MAX_BODY:
                self.close_connection = True
                return self.send(413, {"error": "The file is too big. The limit is 3 MB."})
            raw = self.rfile.read(length)
            if "application/json" not in (self.headers.get("Content-Type") or ""):
                return self.send(415, {"error": "JSON only"})
            data = json.loads(raw.decode("utf-8") or "{}")
            if not isinstance(data, dict):
                raise ValueError("A JSON object is needed.")
            path = urlsplit(self.path).path
            if path == "/api/tickets":
                tickets, count = store.add([{"message": data.get("message"), "customer": data.get("customer")}])
                if not count:
                    raise ValueError("Write a message first.")
                return self.send(201, tickets[0])
            if path == "/api/import":
                tickets, count = store.add(read_csv(str(data.get("csv") or "")))
                return self.send(201, {"added": count, "first": tickets[-14:]})
            if path == "/api/sample":
                tickets, count = store.add(sample_items(), sample=True)
                return self.send(201, {"added": count, "first": tickets[-14:]})
            if path == "/api/sample/clear":
                return self.send(200, {"deleted": store.clear_samples()})
            if m := re.fullmatch(r"/api/tickets/(\d{1,12})(/delete)?", path):
                if m[2]:
                    return self.send(200, {"deleted": store.delete(int(m[1]))})
                ticket = store.change(int(m[1]), **{k: str(data[k]) for k in ("team", "status", "note") if data.get(k)})
                return self.send(200, ticket) if ticket else self.send(404, {"error": "This ticket does not exist."})
            self.send(404, {"error": "Not found"})

        def log_message(self, *args):
            pass
    return Handler


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8510)
    parser.add_argument("--db", default=str(HERE / "tickets.db"))
    args = parser.parse_args()
    store = Store(args.db)
    print(f"Sorting Room: http://127.0.0.1:{args.port}   records: {args.db}", flush=True)
    ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(store, args.port)).serve_forever()
