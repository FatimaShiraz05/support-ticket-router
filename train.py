"""Trains the router and tests it once on the official Banking77 test set. Writes model.npz and results.json.

All choices (model settings, both thresholds) are made on the training set with 5-fold cross-validation.
The test set and other_messages.csv are only used at the end, to measure.
"""

import json
import time

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline

from encoder import embed
from teams import TEAM_OF, URGENT

TEAM_TARGET = 0.99    # of the messages routed without a person, this share must reach the right team
URGENT_TARGET = 0.98  # share of urgent messages that must be flagged

train, test = pd.read_csv("data/train.csv"), pd.read_csv("data/test.csv")
y, y_test = train.category.to_numpy(), test.category.to_numpy()
intents = np.unique(y)
teams = np.array(sorted(set(TEAM_OF.values())))
team_columns = np.array([[TEAM_OF[i] == t for i in intents] for t in teams], float)
urgent_columns = np.array([i in URGENT for i in intents], float)
folds = StratifiedKFold(5, shuffle=True, random_state=0)


def team_of(labels):
    return np.array([TEAM_OF[i] for i in labels])


x = embed(train.text.tolist())
started = time.perf_counter()
x_test = embed(test.text.tolist())
ms = (time.perf_counter() - started) / len(test) * 1000
mean = x.mean(0)
x, x_test = x - mean, x_test - mean

# 1. Model setting, by cross-validation
tries = {}
for c in (3, 10, 30):
    p = cross_val_predict(LogisticRegression(C=c, max_iter=2000), x, y, cv=folds, method="predict_proba")
    tries[c] = (float((intents[p.argmax(1)] == y).mean()), p)
    print(f"C={c}: {tries[c][0]:.4f}")
best_c = max(tries, key=lambda c: tries[c][0])
p = tries[best_c][1]

# 2. Thresholds, on the same cross-validated probabilities
team_p = p @ team_columns.T
confidence, right = team_p.max(1), teams[team_p.argmax(1)] == team_of(y)
order = np.argsort(-confidence)
share_right = np.cumsum(right[order]) / np.arange(1, len(y) + 1)
auto_at = float(confidence[order][np.flatnonzero(share_right >= TEAM_TARGET)[-1]])
is_urgent = np.isin(y, list(URGENT))
urgent_at = float(np.quantile((p @ urgent_columns)[is_urgent], 1 - URGENT_TARGET))

# 3. Final model on all training data
model = LogisticRegression(C=best_c, max_iter=2000).fit(x, y)
np.savez_compressed("model.npz", weights=model.coef_.astype(np.float32), bias=model.intercept_.astype(np.float32),
                    mean=mean, intents=intents.astype(str), auto_at=auto_at, urgent_at=urgent_at)

# 4. The old way, for comparison: words counted with TF-IDF
baseline = make_pipeline(TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True), LogisticRegression(C=10, max_iter=1000))
baseline_guess = baseline.fit(train.text, y).predict(test.text)

# 5. Test, through the same code the app uses
from router import PERSON, probabilities, route  # noqa: E402  (needs the new model.npz)

p = probabilities(x_test + mean)
guess = intents[p.argmax(1)]
routed = route(test.text.tolist())
true_team = team_of(y_test)
final = np.array([r["team"] for r in routed])
auto = final != PERSON
flag = np.array([r["urgent"] for r in routed])
is_urgent = np.isin(y_test, list(URGENT))
other = pd.read_csv("other_messages.csv")
other_routed = route(other.text.tolist())
other["sent_to"] = [r["team"] for r in other_routed]
other["confidence"] = [round(r["confidence"], 3) for r in other_routed]

mistakes = pd.DataFrame({"message": test.text, "right_team": true_team, "sent_to": final,
                         "confidence": [round(r["confidence"], 3) for r in routed]})[auto & (final != true_team)]
results = {
    "train_messages": len(train), "test_messages": len(test), "intents": len(intents), "teams": len(teams),
    "chosen_C": best_c, "auto_at": round(auto_at, 4), "urgent_at": round(urgent_at, 4),
    "intent_accuracy": float((guess == y_test).mean()),
    "baseline_intent_accuracy": float((baseline_guess == y_test).mean()),
    "team_accuracy_if_all_routed": float(np.mean([r["best_guess"] == t for r, t in zip(routed, true_team)])),
    "baseline_team_accuracy": float((team_of(baseline_guess) == true_team).mean()),
    "auto_routed": int(auto.sum()), "auto_routed_share": float(auto.mean()),
    "auto_routed_right": int((final == true_team)[auto].sum()),
    "auto_routed_accuracy": float((final == true_team)[auto].mean()),
    "urgent_messages": int(is_urgent.sum()), "urgent_flagged": int((flag & is_urgent).sum()),
    "false_alarms": int((flag & ~is_urgent).sum()), "not_urgent_messages": int((~is_urgent).sum()),
    "other_messages": len(other), "other_sent_to_person": int((other.sent_to == PERSON).sum()),
    "ms_per_message": round(ms, 1),
    "teams_table": [
        {"team": t, "messages": int((true_team == t).sum()),
         "routed_to_team": int((final == t).sum()), "of_these_right": int(((final == t) & (true_team == t)).sum()),
         "left_for_person": int(((true_team == t) & ~auto).sum())} for t in teams],
    "wrong_routes": mistakes.sort_values("confidence", ascending=False).to_dict("records"),
    "other_table": other.to_dict("records"),
}
with open("results.json", "w", encoding="utf-8") as f:
    json.dump(results, f, indent=1, ensure_ascii=False)
for k, v in results.items():
    if not isinstance(v, list):
        print(f"{k}: {v}")
