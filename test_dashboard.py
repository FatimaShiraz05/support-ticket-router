import csv
import io
import json
import sys
import threading
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent / "dashboard"))
from server import make_handler  # noqa: E402
from store import Store  # noqa: E402

STOLEN, TRANSFER, OTHER = "Someone stole my wallet and my card was in it", "How long does a transfer to Spain take?", "My washing machine is leaking water"


@pytest.fixture
def web(tmp_path):
    db = tmp_path / "t.db"
    server = ThreadingHTTPServer(("127.0.0.1", 0), None)
    port = server.server_address[1]
    server.RequestHandlerClass = make_handler(Store(db), port)
    threading.Thread(target=server.serve_forever, daemon=True).start()

    def call(path, data=None, raw=False, **headers):
        body = None if data is None else json.dumps(data).encode()
        request = urllib.request.Request(f"http://127.0.0.1:{port}{path}", body, {"Content-Type": "application/json", **headers})
        try:
            with urllib.request.urlopen(request) as r:
                out = r.read()
                return r.status, out if raw else json.loads(out)
        except urllib.error.HTTPError as e:
            return e.code, json.loads(e.read())
    call.db = db
    yield call
    server.shutdown()
    server.server_close()


def test_ticket_is_routed_and_saved(web):
    code, t = web("/api/tickets", {"message": STOLEN, "customer": "Aina"})
    assert code == 201 and (t["team"], t["urgent"], t["status"], t["customer"]) == ("Security and fraud", 1, "Open", "Aina")
    assert Store(web.db).get(t["id"])["message"] == STOLEN      # a new program finds it in the file
    assert len(t["topics"]) == 3 and "Security and fraud" in t["history"][0]["what"]


def test_changes_are_kept_in_the_history(web):
    t = web("/api/tickets", {"message": OTHER})[1]
    assert t["team"] == "Person decides"
    t = web(f"/api/tickets/{t['id']}", {"team": "Transfers", "status": "Solved", "note": "Called the customer"})[1]
    assert (t["team"], t["status"], t["model_team"]) == ("Transfers", "Solved", "Person decides")
    assert [h["what"] for h in t["history"]][1:] == ["Moved from Person decides to Transfers.", "Status: Open to Solved.", "Note: Called the customer"]
    assert web(f"/api/tickets/{t['id']}", {"team": "Kitchen"})[0] == 400
    assert web("/api/tickets/999", {"status": "Solved"})[0] == 404


def test_search_filters_and_counts(web):
    for m in (STOLEN, TRANSFER, TRANSFER, OTHER):
        web("/api/tickets", {"message": m})
    web("/api/tickets/2", {"status": "Solved"})
    find = lambda q: web("/api/tickets?" + q)[1]["total"]
    assert [find(q) for q in ("", "q=wallet", "q=%25", "q=T-0003", "team=Transfers", "team=Transfers&status=Open", "urgent=1")] == [4, 1, 0, 1, 2, 1, 1]
    assert web("/api/tickets")[1]["rows"][0]["message"] == STOLEN       # urgent is always first
    s = web("/api/summary")[1]
    assert (s["total"], s["waiting"], s["urgent"], s["person"], s["solved"], s["routed"], s["moved"]) == (4, 3, 1, 1, 1, 3, 0)
    assert s["boxes"]["Transfers"]["waiting"] == 1 and sum(d["n"] for d in s["days"]) == 4


def test_samples_can_be_removed_without_own_tickets(web):
    web("/api/tickets", {"message": STOLEN})
    assert web("/api/sample", {})[1]["added"] == 90
    s = web("/api/summary")[1]
    assert s["total"] == 91 and sum(d["n"] for d in s["days"]) == 91 and sum(b["waiting"] for b in s["boxes"].values()) == s["waiting"]
    assert web("/api/sample/clear", {})[1]["deleted"] == 90
    assert web("/api/tickets")[1]["rows"][0]["message"] == STOLEN


def test_csv_in_and_out(web):
    text = '﻿Name,Message\nAli,"=HYPERLINK(""x"") my card, lost"\nMei,\nRavi,' + TRANSFER
    assert web("/api/import", {"csv": text})[1]["added"] == 2           # the empty message is skipped
    assert web("/api/import", {"csv": "a,b\n1,2"})[0] == 400 and web("/api/import", {"csv": ""})[0] == 400
    rows = list(csv.DictReader(io.StringIO(web("/api/export.csv", raw=True)[1].decode("utf-8-sig"))))
    assert [r["customer"] for r in rows] == ["Ali", "Ravi"] and rows[0]["message"].startswith("'=HYPER")


def test_bad_input_and_other_websites(web):
    assert web("/api/tickets", {"message": "  "})[0] == 400
    assert web("/api/tickets", [1])[0] == 400
    assert web("/api/tickets", {"message": "x" * 5000})[1]["message"] == "x" * 1000
    assert web("/api/summary", Origin="https://evil.example")[0] == 403
    assert web("/api/summary", Host="evil.example")[0] == 403
    t = web("/api/tickets", {"message": "<script>alert(1)</script> '); DROP TABLE tickets;--"})[1]
    assert web(f"/api/tickets/{t['id']}/delete", {})[1]["deleted"] == 1 and web("/api/summary")[1]["total"] == 1
