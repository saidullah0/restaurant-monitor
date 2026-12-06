"""Results page.  Run: streamlit run app.py"""
from pathlib import Path

import pandas as pd
import streamlit as st

import kpis

st.title("Intelligent Restaurant Monitoring System")
st.caption("Offline results viewer")

event_files = sorted(Path("outputs").glob("*_events.csv"))
if not event_files:
    st.info("No results yet. Run process_video.py first.")
    st.stop()

choice = st.selectbox("Clip", [f.name.replace("_events.csv", "") for f in event_files])
video = Path(f"outputs/{choice}_annotated.mp4")
events = pd.read_csv(f"outputs/{choice}_events.csv")

if video.exists():
    st.video(str(video))
    st.caption("If the video does not play, convert it: ffmpeg -i in.mp4 -c:v libx264 out.mp4")

st.subheader("Event log")
st.dataframe(events[events.event == "STATE_CHANGE"], use_container_width=True)

st.subheader("KPIs per table")
k = kpis.compute(events)
st.dataframe(k, use_container_width=True)
st.bar_chart(k.set_index("table")[["free_s", "occupied_s", "eating_s", "needs_cleaning_s"]])
