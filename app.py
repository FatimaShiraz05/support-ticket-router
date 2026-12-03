import json
from pathlib import Path

import pandas as pd
import streamlit as st

from router import AUTO_AT, PERSON, route

HERE = Path(__file__).parent
R = json.loads((HERE / "results.json").read_text(encoding="utf-8"))
MAX_ROWS = 5000
EXAMPLES = [
    "Someone stole my wallet and my card was in it",
    "I sent money to my brother yesterday and he still does not have it",
    "Why was I charged extra when I paid in euros?",
    "My washing machine is leaking water",
]

st.set_page_config(page_title="Support Ticket Router", page_icon="📬", layout="centered")
st.title("📬 Support Ticket Router")
st.write("Reads a bank customer's message, picks the right team and flags urgent cases. "
         "When it is not sure, it says so and a person decides.")

one, many, test = st.tabs(["One message", "Many messages (CSV)", "Test results"])

with one:
    example = st.selectbox("Try an example", EXAMPLES)
    message = st.text_area("Or write your own message (English)", example, key=f"text-{example}", max_chars=1000, height=80)
    if message.strip():
        r = route([message])[0]
        if r["urgent"]:
            st.error("**Urgent:** this may be a lost card or a payment the customer did not make.")
        if r["team"] == PERSON:
            st.warning(f"**{PERSON}.** The best guess is {r['best_guess']}, but the model is only "
                       f"{r['confidence']:.0%} sure. It needs {AUTO_AT:.0%}.")
        else:
            st.success(f"**Send to: {r['team']}** ({r['confidence']:.0%} sure)")
        st.caption("Closest topics")
        st.dataframe(pd.DataFrame([{"Topic": name.replace("_", " ").strip("?"), "Probability": p} for name, p in r["intents"]]),
                     hide_index=True, column_config={"Probability": st.column_config.ProgressColumn(
                         format="percent", min_value=0, max_value=1)})

with many:
    st.write(f"Upload a CSV with one message per row (up to {MAX_ROWS:,} rows), or use the sample. "
             "Please do not upload real customer data to this public demo.")
    upload = st.file_uploader("CSV file", type="csv")
    try:
        table = pd.read_csv(upload or HERE / "sample_messages.csv", dtype=str, keep_default_na=False)
    except (ValueError, UnicodeDecodeError) as error:
        st.error(f"This file could not be read as a CSV: {error}")
        st.stop()
    if table.empty:
        st.error("This file has no rows.")
        st.stop()
    names = list(table.columns)
    column = st.selectbox("Column with the message", names, index=names.index("message") if "message" in names else 0)
    if len(table) > MAX_ROWS:
        st.warning(f"The file has {len(table):,} rows. Only the first {MAX_ROWS:,} are used.")
        table = table.head(MAX_ROWS)
    routed = route(table[column].tolist())
    table["send_to"] = [r["team"] for r in routed]
    table["urgent"] = ["yes" if r["urgent"] else "" for r in routed]
    table["confidence"] = [round(r["confidence"], 2) for r in routed]
    table["best_guess"] = [r["best_guess"] for r in routed]
    a, b, c = st.columns(3)
    a.metric("Messages", f"{len(table):,}")
    b.metric("Left for a person", f"{(table.send_to == PERSON).sum():,}")
    c.metric("Urgent", f"{(table.urgent == 'yes').sum():,}")
    st.dataframe(table.sort_values("urgent", ascending=False, kind="stable"), hide_index=True)
    st.download_button("Download as CSV", table.to_csv(index=False).encode("utf-8-sig"), "routed_messages.csv", "text/csv")

with test:
    st.write(f"Tested on {R['test_messages']:,} messages from the official Banking77 test set. "
             "They were not used to train the model or to choose any setting. "
             "(6 of them also appear in the official training set.)")
    a, b, c = st.columns(3)
    a.metric("Routed without a person", f"{R['auto_routed_share']:.1%}")
    b.metric("Of these, right team", f"{R['auto_routed_accuracy']:.1%}")
    c.metric("Urgent messages flagged", f"{R['urgent_flagged']} of {R['urgent_messages']}")
    st.subheader("By team")
    st.dataframe(pd.DataFrame(R["teams_table"]).rename(columns=lambda n: n.replace("_", " ").capitalize()), hide_index=True)
    st.subheader(f"All {len(R['wrong_routes'])} messages sent to the wrong team")
    st.dataframe(pd.DataFrame(R["wrong_routes"]).rename(columns=lambda n: n.replace("_", " ").capitalize()), hide_index=True)
    st.subheader("Messages it was not trained for")
    st.write(f"I wrote {R['other_messages']} messages about other things or in other languages. "
             f"{R['other_sent_to_person']} went to a person, as they should. The other "
             f"{R['other_messages'] - R['other_sent_to_person']} were sent to a team by mistake.")
    st.dataframe(pd.DataFrame(R["other_table"]).rename(columns=lambda n: n.replace("_", " ").capitalize()), hide_index=True)

st.caption("Data: Banking77 by PolyAI (CC BY 4.0). The teams are my own grouping. "
           "[Code on GitHub](https://github.com/FatimaShiraz05/support-ticket-router)")
