"""Decides the team for a customer message, or sends it to a person when the model is not sure."""

from pathlib import Path

import numpy as np

from encoder import embed
from teams import TEAM_OF, URGENT

PERSON = "Person decides"
_m = np.load(Path(__file__).parent / "model.npz")
INTENTS = [str(i) for i in _m["intents"]]
AUTO_AT = float(_m["auto_at"])      # the team must be at least this likely
URGENT_AT = float(_m["urgent_at"])  # low on purpose: a missed stolen card costs more than a false alarm
TEAM_NAMES = sorted(set(TEAM_OF.values()))
_TEAM_COLUMNS = np.array([[TEAM_OF[i] == t for i in INTENTS] for t in TEAM_NAMES], float)
_URGENT_COLUMNS = np.array([i in URGENT for i in INTENTS], float)


def probabilities(vectors):
    scores = (vectors - _m["mean"]) @ _m["weights"].T + _m["bias"]
    scores = np.exp(scores - scores.max(1, keepdims=True))
    return scores / scores.sum(1, keepdims=True)


def decide(p):
    """p: one row of 77 intent probabilities."""
    team_p = _TEAM_COLUMNS @ p
    best = int(team_p.argmax())
    sure = team_p[best] >= AUTO_AT
    return {
        "team": TEAM_NAMES[best] if sure else PERSON,
        "best_guess": TEAM_NAMES[best],
        "confidence": float(team_p[best]),
        "urgent": bool(_URGENT_COLUMNS @ p >= URGENT_AT),
        "intents": [(INTENTS[i], float(p[i])) for i in np.argsort(-p)[:3]],
    }


def route(texts):
    texts = [str(t).strip() for t in texts]
    results = [decide(p) for p in probabilities(embed(texts))] if texts else []
    for text, result in zip(texts, results):
        if len(text.split()) < 2:  # "hi", "???" or an empty message says nothing
            result["team"] = PERSON
    return results
