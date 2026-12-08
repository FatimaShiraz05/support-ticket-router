# Support Ticket Router

[![CI](https://github.com/FatimaShiraz05/support-ticket-router/actions/workflows/ci.yml/badge.svg)](https://github.com/FatimaShiraz05/support-ticket-router/actions/workflows/ci.yml)

**🔴 Live demo: [fatima-ticket-router.streamlit.app](https://fatima-ticket-router.streamlit.app)**

**▶ Animated demo, no install: [fatimashiraz05.github.io/support-ticket-router](https://fatimashiraz05.github.io/support-ticket-router/)** (replay of a real tested run)

Reads a bank customer's message, picks the right team and flags urgent cases such as a stolen card. When the model is not sure, it does not guess: the message goes to a person.

It runs on a normal CPU, with no API key and no cost per message.

![One message](screenshots/one-message.png)

## Results

Tested on the official test set of [Banking77](https://github.com/PolyAI-LDN/task-specific-datasets): 3,080 customer messages that were not used to train the model or to choose any setting.

| | This model | TF-IDF (word counting) |
|---|---|---|
| Right topic, out of 77 | **93.0%** | 89.4% |
| Right team, out of 8, if every message is routed | **97.8%** | 95.8% |

With the "ask a person" rule switched on:

| | |
|---|---|
| Messages routed without a person | 2,930 of 3,080 (**95.1%**) |
| Of these, sent to the right team | 2,907 of 2,930 (**99.2%**) |
| Urgent messages flagged | **277 of 280** |
| False alarms | 15 of 2,800 messages that were not urgent |
| Time per message on a laptop (Intel i5-1235U) | about 2 ms, in batches |

All 23 wrong routes are listed in the app and in [`results.json`](results.json).

![Test results](screenshots/test-results.png)

## How it works

1. **Embedding:** a small language model ([all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2), 23 MB, ONNX) turns the message into 384 numbers that describe its meaning.
2. **Classifier:** a logistic regression that I trained on 10,003 messages gives a probability for each of the 77 topics.
3. **Team:** the probabilities of the topics that belong to one team are added up. Two similar topics in the same team do not matter for routing.
4. **Sure enough?** Below 70% the message goes to a person. This limit comes from 5-fold cross-validation on the training set, with the goal that 99% of routed messages reach the right team.
5. **Urgent?** This has its own, much lower limit (22%), because missing a stolen card costs more than a false alarm.

## Limits

- **English only.** I tried 5 messages in Malay and Roman Urdu. All went to a person, which is right, but "Kad saya hilang semalam" (I lost my card yesterday) was not flagged as urgent.
- **Topics it has never seen.** I wrote 35 messages that it was not trained for. 30 went to a person, but 5 were sent to a team. Example: "Do you offer travel insurance?" went to Account and identity.
- **The urgent flag can be wrong for unrelated messages.** "Do you sell phone cases?" in the sample file is flagged.
- The 8 teams are my own grouping of the 77 topics ([`teams.py`](teams.py)). A real bank would use its own teams and its own messages.
- 6 of the 3,080 test messages also appear in the official training set. I left the dataset as it is, so the numbers can be compared with other work.

## Run it

```bash
pip install -r requirements.txt
streamlit run app.py
```

The first start downloads the language model (23 MB) and checks that it is the expected file.

To train and test again:

```bash
pip install -r requirements-train.txt
python train.py
pytest
```

One of the tests counts the published numbers again from the raw test file, without using `train.py`.

## The Sorting Room (dashboard with saved records)

![The Sorting Room dashboard with sample tickets](screenshots/sorting-room.png)

```bash
python dashboard/server.py
```

Then open http://127.0.0.1:8510. A message flies to its team's box, and every ticket is saved in a SQLite file (`dashboard/tickets.db`).

- Search, filter, change the status, write notes, and drag a ticket to another team. Every change is kept in the ticket's history.
- Counts how often a person corrected the model
- CSV import and download, dark and light mode, works on a phone-sized screen

It has no login and only opens on the same computer. The online demo above is the Streamlit app, not this dashboard. The sample tickets are messages from the test set with made-up customers, dates and statuses.

## Files

| File | What it does |
|---|---|
| `encoder.py` | Text to 384 numbers |
| `router.py` | Team, urgent flag, or "Person decides" |
| `train.py` | Training, limits and the final test |
| `teams.py` | Which topic belongs to which team |
| `app.py` | Streamlit app: one message, a CSV file, test results |
| `dashboard/` | The Sorting Room: `store.py` (database), `server.py`, `index.html` |
| `other_messages.csv` | My 35 messages outside the training topics |

## Data and licences

Messages: Banking77 by PolyAI, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), unchanged, in `data/`. Paper: Casanueva et al., [Efficient Intent Detection with Dual Sentence Encoders](https://arxiv.org/abs/2003.04807), 2020. Language model: all-MiniLM-L6-v2, Apache 2.0.
