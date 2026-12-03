import json

import numpy as np
import pandas as pd
import pytest

from encoder import embed
from router import AUTO_AT, INTENTS, PERSON, TEAM_NAMES, decide, route
from teams import TEAM_OF, TEAMS, URGENT

RESULTS = json.load(open("results.json", encoding="utf-8"))


def test_every_intent_has_one_team():
    assert sum(len(i) for i in TEAMS.values()) == 77 == len(TEAM_OF)
    assert set(TEAM_OF) == set(INTENTS) == set(json.load(open("data/categories.json")))
    assert URGENT <= set(TEAM_OF)


@pytest.mark.parametrize("text, team, urgent", [
    ("Someone stole my wallet and my card was in it", "Security and fraud", True),
    ("How long does a transfer to Spain take?", "Transfers", False),
    ("I want to close my account", "Account and identity", False),
    ("My washing machine is leaking water", PERSON, False),
])
def test_examples(text, team, urgent):
    r = route([text])[0]
    assert (r["team"], r["urgent"]) == (team, urgent)


def test_unsure_goes_to_a_person():
    r = decide(np.full(77, 1 / 77))
    assert r["team"] == PERSON and r["confidence"] < AUTO_AT and r["best_guess"] in TEAM_NAMES


def test_empty_and_odd_input():
    assert route([]) == []
    assert [r["team"] for r in route(["", "   ", "card", "😀", None])] == [PERSON] * 5
    assert len(route(["my card " * 2000])) == 1


def test_batch_gives_the_same_answer_as_one_by_one():
    texts = pd.read_csv("data/test.csv").text.sample(60, random_state=1).tolist()
    batch, single = route(texts), [route([t])[0] for t in texts]
    assert [r["best_guess"] for r in batch] == [r["best_guess"] for r in single]
    assert max(abs(a["confidence"] - b["confidence"]) for a, b in zip(batch, single)) < 0.05


def test_vectors_have_length_one():
    assert np.allclose(np.linalg.norm(embed(["a card", "another message"]), axis=1), 1, atol=1e-5)


def test_published_numbers_can_be_repeated():
    """Counts everything again from the raw test file, without train.py."""
    test = pd.read_csv("data/test.csv")
    routed = route(test.text.tolist())
    pairs = [(r, TEAM_OF[c], c in URGENT) for r, c in zip(routed, test.category)]
    auto = [(r, t) for r, t, _ in pairs if r["team"] != PERSON]
    assert len(auto) == RESULTS["auto_routed"]
    assert sum(r["team"] == t for r, t in auto) == RESULTS["auto_routed_right"]
    assert sum(r["urgent"] for r, _, u in pairs if u) == RESULTS["urgent_flagged"]
    assert sum(r["urgent"] for r, _, u in pairs if not u) == RESULTS["false_alarms"]
