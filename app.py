"""Web interface: check table states on an image or a video.

Run: streamlit run app.py
"""
import base64
import html
import random
import tempfile
from pathlib import Path

import altair as alt
import cv2
import numpy as np
import pandas as pd
import streamlit as st
from ultralytics import YOLO

import config
import kpis
from core import is_occupancy_model, load_zones
from process_image import run_image
from process_video import run_video

st.set_page_config(page_title="Table Watch", page_icon="🍽️", layout="wide")

STATES = list(config.STATE_HEX)

FONT = base64.b64encode(Path("assets/archivo.woff2").read_bytes()).decode()   # bundled: works offline

CSS = """
<style>
@font-face { font-family: 'Archivo'; src: url(data:font/woff2;base64,FONT_B64) format('woff2');
             font-weight: 100 900; font-stretch: 62% 125%; font-display: swap; }

html, body, [class*="css"], .stMarkdown, .stButton button, .stTabs button,
[data-testid="stMetricValue"], [data-testid="stMetricLabel"] {
  font-family: 'Archivo', system-ui, sans-serif;
}
.block-container { padding-top: 2.2rem; max-width: 1240px; }

/* Masthead */
.mast { display: flex; align-items: flex-end; justify-content: space-between; gap: 2rem;
        flex-wrap: wrap; margin-bottom: .4rem; }
.mast h1 { font-family: 'Archivo'; font-stretch: 68%; font-weight: 800; font-size: 3.6rem;
           line-height: .95; letter-spacing: -.01em; margin: 0; padding: 0; color: #1C2430; }
.mast p { margin: .5rem 0 0; color: #4A5664; font-size: 1.02rem; max-width: 46ch; line-height: 1.45; }
.legend { display: flex; gap: 1rem; flex-wrap: wrap; font-size: .9rem; color: #4A5664; }
.legend span { display: inline-flex; align-items: center; gap: .4rem; }
.legend i { width: .8rem; height: .8rem; border-radius: 2px; display: inline-block; }

/* The ticket rail: the one bold element */
.rail-wrap { margin: 1.2rem 0 1.6rem; }
.rail { height: 14px; border-radius: 7px;
        background: linear-gradient(180deg, #C9D1D8 0%, #F7F9FA 35%, #9AA6B2 70%, #7D8996 100%);
        box-shadow: 0 2px 0 rgba(28,36,48,.18); position: relative; z-index: 2; }
.tickets { display: flex; gap: 1.1rem; flex-wrap: wrap; padding: 0 1.2rem; margin-top: -4px; }
.ticket { --c: #2F8F5B; position: relative; width: 168px; background: #FFFEFB;
          padding: 1.15rem .95rem 1.35rem; color: #1C2430;
          border-top: 7px solid var(--c);
          box-shadow: 0 6px 14px -6px rgba(28,36,48,.35);
          transform-origin: top center;
          -webkit-mask: conic-gradient(from -45deg at bottom, #0000, #000 1deg 89deg, #0000 90deg) 50% / 14px 100%;
                  mask: conic-gradient(from -45deg at bottom, #0000, #000 1deg 89deg, #0000 90deg) 50% / 14px 100%; }
.ticket:nth-child(odd)  { transform: rotate(-1.2deg); }
.ticket:nth-child(even) { transform: rotate(.9deg); }
.ticket::before { content: ""; position: absolute; top: -7px; left: 50%; width: 34px; height: 10px;
                  margin-left: -17px; background: #6E7A87; border-radius: 0 0 4px 4px; }
.t-no { font-stretch: 75%; font-weight: 800; font-size: 2.1rem; line-height: 1; }
.t-state { font-weight: 700; font-size: 1.05rem; color: var(--c); margin-top: .35rem; }
.t-meta { font-size: .85rem; color: #5B6673; margin-top: .55rem; border-top: 1px dashed #C9D1D8;
          padding-top: .5rem; line-height: 1.5; }
.ticket.ghost { opacity: .72; }
@keyframes drop { from { transform: translateY(-18px) rotate(0); opacity: 0; } }
.rail-wrap.fresh .ticket { animation: drop .45s cubic-bezier(.2,.8,.3,1.2) backwards; }
.rail-wrap.fresh .ticket:nth-child(2) { animation-delay: .06s; }
.rail-wrap.fresh .ticket:nth-child(3) { animation-delay: .12s; }
.rail-wrap.fresh .ticket:nth-child(4) { animation-delay: .18s; }
@media (prefers-reduced-motion: reduce) { .rail-wrap.fresh .ticket { animation: none; } }

[data-testid="stHeaderActionElements"] { display: none; }
@media (max-width: 640px) {
  .mast h1 { font-size: 2.8rem; }
  .tickets { gap: .7rem; padding: 0 .4rem; }
  .ticket { width: calc(50% - .35rem); padding: .9rem .75rem 1.15rem; }
  .t-no { font-size: 1.7rem; }
}
.empty { border: 2px dashed #C3CBD3; border-radius: 6px; padding: 2.2rem 1.5rem; text-align: center;
         color: #4A5664; background: #F6F8F9; }
.note { font-size: .88rem; color: #5B6673; }
[data-testid="stMetric"] { background: #FFFFFF; border-left: 5px solid #1C2430; padding: .7rem 1rem; }
[data-testid="stMetricValue"] { font-stretch: 80%; font-weight: 800; }
.stTabs [data-baseweb="tab-list"] { gap: 1.5rem; }
.stTabs [data-baseweb="tab"] { font-weight: 600; font-size: 1.02rem; }
</style>
"""
st.markdown(CSS.replace("FONT_B64", FONT), unsafe_allow_html=True)


# ---------- helpers ----------
@st.cache_resource(show_spinner="Loading the model…")
def get_model(path):
    return YOLO(path)


def model_choices():
    found = [str(p) for p in sorted(Path("weights").glob("*.pt"))]
    opts = found + [m for m in [config.MODEL_PATH, config.FALLBACK_MODEL, "yolo26n.pt"] if m not in found]
    return list(dict.fromkeys(opts))


def rail(states, counts=None, fresh=False, ghost=False):
    """Render table states as order tickets hanging on a rail."""
    tickets = []
    for t, s in states.items():
        meta = ""
        if isinstance(counts, dict) and isinstance(counts.get(t), str):
            meta = counts[t]
        elif counts and t in counts:
            p, d = counts[t]["people"], counts[t]["dishes"]
            meta = (f"{p} {'person' if p == 1 else 'people'}<br>"
                    f"{d} {'dish' if d == 1 else 'dishes'}")
        elif isinstance(counts, str):
            meta = counts
        tickets.append(
            f'<div class="ticket{" ghost" if ghost else ""}" style="--c:{config.STATE_HEX[s]}">'
            f'<div class="t-no">{html.escape(t)}</div><div class="t-state">{s}</div>'
            + (f'<div class="t-meta">{meta}</div>' if meta else "") + "</div>")
    cls = "rail-wrap fresh" if fresh else "rail-wrap"
    return f'<div class="{cls}"><div class="rail"></div><div class="tickets">{"".join(tickets)}</div></div>'


def to_rgb(bgr):
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def zones_for(mode, shape=None):
    if mode == "zones.json":
        return load_zones()
    if mode == "frame":
        if shape is None:
            return "frame"
        h, w = shape[:2]
        return {"T1": np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], dtype=np.int32)}
    return None  # auto


def timeline(events):
    rows = []
    for table, g in events.sort_values("time_s").groupby("table"):
        g = g.reset_index(drop=True)
        for i in range(len(g) - 1):
            if g.time_s[i + 1] > g.time_s[i]:
                rows.append(dict(table=table, start=g.time_s[i], end=g.time_s[i + 1], state=g.state[i]))
    df = pd.DataFrame(rows)
    if df.empty:
        return None
    return (alt.Chart(df).mark_bar(cornerRadius=2).encode(
        x=alt.X("start:Q", title="Seconds into the video"),
        x2="end:Q",
        y=alt.Y("table:N", title=None, sort=sorted(df.table.unique()),
                scale=alt.Scale(paddingInner=0.35)),
        color=alt.Color("state:N", scale=alt.Scale(domain=STATES, range=[config.STATE_HEX[s] for s in STATES]),
                        legend=alt.Legend(title=None, orient="top")),
        tooltip=["table", "state", alt.Tooltip("start:Q", format=".1f"), alt.Tooltip("end:Q", format=".1f")],
    ).properties(height=44 * df.table.nunique() + 20, background="transparent")
        .configure_view(strokeWidth=0)
        .configure_axis(labelFont="Archivo", titleFont="Archivo", labelFontSize=13)
        .configure_axis(grid=False, domainColor="#8A96A3", tickColor="#8A96A3", labelColor="#4A5664",
                        titleColor="#4A5664", titleFontWeight="normal")
        .configure_legend(labelFont="Archivo", labelFontSize=13, labelColor="#1C2430"))


def show_video_results(video_path, events, key):
    last = events[events.event == "END"].set_index("table")["state"].to_dict()
    if last:
        st.markdown("#### How the tables ended")
        st.markdown(rail(last, "at the end of the clip"), unsafe_allow_html=True)

    left, right = st.columns([3, 2], gap="large")
    with left:
        if video_path and Path(video_path).exists():
            st.video(str(video_path))
        else:
            st.markdown('<div class="empty">The annotated video for this clip was not found.</div>',
                        unsafe_allow_html=True)
    with right:
        k = kpis.compute(events)
        c1, c2 = st.columns(2)
        c1.metric("Tables watched", len(k))
        c2.metric("State changes", int(k.state_changes.sum()))
        c3, c4 = st.columns(2)
        c3.metric("Average use", f"{k['utilisation_%'].mean():.0f}%")
        waits = k.avg_cleaning_wait_s[k.avg_cleaning_wait_s > 0]
        c4.metric("Cleaning wait", f"{waits.mean():.0f} s" if len(waits) else "None")
        st.caption("Use = time a table was Occupied or Eating. Cleaning wait = how long a dirty "
                   "table waited before it was cleared.")

    st.markdown("#### Timeline")
    chart = timeline(events)
    if chart is not None:
        n = events.table.nunique()
        st.altair_chart(chart, width="stretch", height=44 * n + 90, theme=None)

    with st.expander("KPIs per table and the event log"):
        st.dataframe(kpis.compute(events), width="stretch", hide_index=True)
        st.dataframe(events[events.event == "STATE_CHANGE"], width="stretch", hide_index=True)

    d1, d2, _ = st.columns([1, 1, 2])
    d1.download_button("Download event log (CSV)", events.to_csv(index=False), "events.csv",
                       "text/csv", key=f"csv_{key}", width="stretch")
    if video_path and Path(video_path).exists():
        d2.download_button("Download video", Path(video_path).read_bytes(), Path(video_path).name,
                           "video/mp4", key=f"vid_{key}", width="stretch")


# ---------- sidebar ----------
with st.sidebar:
    st.markdown("### Settings")
    choices = model_choices()
    model_path = st.selectbox("Model", choices, index=0,
                              help="weights/best.pt is your trained model. yolo26n.pt is the general "
                                   "pretrained model, good for a quick demo before training.")
    trained = Path(model_path).name == "best.pt"
    occupancy_model = Path(model_path).name.startswith("occupancy")
    st.caption("Free / occupied table model: it judges each table directly" if occupancy_model else
               "Trained on restaurant images" if trained else
               "General model (not trained on restaurants)" if "yolo26" in Path(model_path).name else
               "Earlier model, kept for comparison")
    conf = st.slider("Detection confidence", 0.10, 0.70, float(config.CONF), 0.05,
                     help="How sure the model must be before it shows an object. 0.35 is best for most "
                          "photos. Lower finds more objects but makes more mistakes.")
    if conf > 0.6:
        st.warning("High confidence hides most people and dishes, so tables look Free or Occupied "
                   "instead of Eating. Use about 0.35.")
    zone_opts = {"Find tables automatically": "auto", "Whole picture is one table": "frame"}
    if Path(config.ZONES_FILE).exists():
        zone_opts["My saved zones (zones.json)"] = "zones.json"
    zone_mode = zone_opts[st.radio("Table zones", list(zone_opts))]
    if zone_mode == "frame":
        st.caption("Everyone in the picture counts for one table T1, even people standing or "
                   "passing by. Use only for a close-up of a single table.")
    use_backup = st.toggle("Use the general model when no tables are found", value=True,
                           help="The trained model knows CCTV views like the dataset. For other photos "
                                f"(top-down, different tables) the general {config.FALLBACK_MODEL} often "
                                "finds the tables instead.")
    helper_on = (not occupancy_model) and st.toggle("Double-check people with the general model", value=False,
                          help="Also counts people that the general YOLO26s model sees and the trained model "
                               "missed (useful for unusual camera angles, e.g. straight from above). "
                               "Videos take about twice as long.")
    stride = st.select_slider("Video speed", options=[1, 2, 3, 5], value=2,
                              format_func=lambda s: {1: "Every frame", 2: "Every 2nd frame",
                                                     3: "Every 3rd frame"}.get(s, f"Every {s}th frame"),
                              help="Skipping frames makes videos process faster on a laptop.")

model = get_model(model_path)

# ---------- masthead ----------
legend = "".join(f'<span><i style="background:{c}"></i>{s}</span>' for s, c in config.STATE_HEX.items())
st.markdown(f"""
<div class="mast">
  <div><h1>Table Watch</h1>
  <p>Upload a photo or a clip of a dining room. Every table gets a ticket that says whether it is
  free, taken, mid-meal or waiting to be cleared.</p></div>
  <div class="legend">{legend}</div>
</div>""", unsafe_allow_html=True)

tab_img, tab_vid, tab_saved, tab_how = st.tabs(["Photo", "Video", "Saved results", "How it works"])

# ---------- photo ----------
with tab_img:
    up, sample = st.columns([3, 1], vertical_alignment="bottom")
    file = up.file_uploader("Photo of the dining room", type=["jpg", "jpeg", "png", "bmp", "webp"],
                            key="img_up")
    samples = sorted(Path("data/images/test").glob("*.jpg"))
    if samples and sample.button("Try a test-set photo", width="stretch"):
        st.session_state.sample = str(random.choice(samples))

    img, label = None, None
    if file is not None:
        img = cv2.imdecode(np.frombuffer(file.getvalue(), np.uint8), cv2.IMREAD_COLOR)
        label = file.name
        st.session_state.pop("sample", None)
    elif st.session_state.get("sample"):
        img, label = cv2.imread(st.session_state.sample), Path(st.session_state.sample).name

    if img is None:
        st.markdown(rail({"T1": "Free", "T2": "Occupied", "T3": "Eating", "T4": "Needs cleaning"},
                         "example ticket", ghost=True), unsafe_allow_html=True)
        st.markdown('<div class="empty">Drop a photo above, or try one from the test set, to see each '
                    "table's state.</div>", unsafe_allow_html=True)
    else:
        helper = get_model(config.FALLBACK_MODEL) if helper_on and model_path != config.FALLBACK_MODEL else None
        out = run_image(img, model, zones_for(zone_mode, img.shape), conf, helper)
        if not out["zones"] and zone_mode == "auto" and use_backup and model_path != config.FALLBACK_MODEL:
            backup = run_image(img, get_model(config.FALLBACK_MODEL), None, conf, helper)
            if backup["zones"]:
                out = backup
                st.info(f"The trained model found no tables here, so the general model "
                        f"({config.FALLBACK_MODEL}) was used for this photo.")
        if out["states"]:
            occ = is_occupancy_model(model.names)
            meta = ({t: ("model sees it as occupied" if c["people"] else "model sees it as free")
                     for t, c in out["counts"].items()} if occ else out["counts"])
            st.markdown(rail(out["states"], meta, fresh=True), unsafe_allow_html=True)
        else:
            st.warning("No tables found in this photo. Choose 'Whole picture is one table' in the "
                       "sidebar, or lower the detection confidence.")
        a, b = st.columns(2, gap="medium")
        a.image(to_rgb(img), caption=f"Original: {label}", width="stretch")
        b.image(to_rgb(out["annotated"]), caption="What the model sees", width="stretch")

        if out["objects"]:
            objs = pd.DataFrame(sorted(out["objects"].items(), key=lambda x: -x[1]), columns=["object", "count"])
            st.markdown("#### Objects found")
            st.altair_chart(alt.Chart(objs).mark_bar(color="#1C2430", cornerRadius=2).encode(
                x=alt.X("count:Q", title=None, axis=alt.Axis(tickMinStep=1)),
                y=alt.Y("object:N", sort="-x", title=None),
                tooltip=["object", "count"]).properties(height=28 * len(objs) + 20)
                .configure_view(strokeWidth=0).configure_axis(labelFont="Archivo", labelFontSize=13),
                width="stretch", height=28 * len(objs) + 60)
        ok, buf = cv2.imencode(".jpg", out["annotated"])
        st.download_button("Download annotated photo", buf.tobytes(), f"{Path(label).stem}_annotated.jpg",
                           "image/jpeg")

# ---------- video ----------
with tab_vid:
    vfile = st.file_uploader("Clip of the dining room", type=["mp4", "avi", "mov", "mkv"], key="vid_up")
    if vfile is None and "video_result" not in st.session_state:
        st.markdown('<div class="empty">Upload a clip from a fixed camera. A minute of video takes about '
                    "a minute to check on a laptop with every 2nd frame.</div>", unsafe_allow_html=True)
    if vfile is not None and st.button("Check this clip", type="primary"):
        tmp = Path(tempfile.mkdtemp()) / vfile.name
        tmp.write_bytes(vfile.getvalue())
        bar = st.progress(0.0, text="Finding tables…")
        live_rail = st.empty()
        live_frame = st.columns([3, 2])[0].empty()
        step = {"n": 0}

        def progress(frac, frame, states):
            step["n"] += 1
            bar.progress(frac, text=f"Checking the clip… {frac:.0%}")
            if step["n"] % 5 == 1:
                live_rail.markdown(rail(states, "live"), unsafe_allow_html=True)
                live_frame.image(to_rgb(frame), width="stretch")

        try:
            saved = Path("data/videos") / f"{Path(vfile.name).stem}_zones.json"
            zones = zones_for(zone_mode)
            if zone_mode == "auto" and saved.exists():
                zones = load_zones(str(saved))
                st.info(f"Using the table zones saved for this video ({saved.name}).")
            res = run_video(tmp, model_path, zones, conf, stride,
                            name=Path(vfile.name).stem, on_progress=progress,
                            fallback=config.FALLBACK_MODEL if use_backup else None,
                            helper=config.FALLBACK_MODEL if helper_on else None)
            st.session_state.video_result = res
        except Exception as e:
            st.error(f"Could not process this clip: {e}")
        bar.empty()
        live_rail.empty()
        live_frame.empty()

    res = st.session_state.get("video_result")
    if res:
        if not res["zones"]:
            st.warning("No tables were found at the start of this clip. Choose 'Whole picture is one table' "
                       "in the sidebar and check it again.")
        else:
            if res.get("model") and res["model"] != model_path:
                st.info(f"The trained model found no tables in this clip, so the general model "
                        f"({res['model']}) was used.")
            show_video_results(res["video"], res["events"], "new")

# ---------- saved ----------
with tab_saved:
    files = sorted(Path("outputs").glob("*_events.csv"), key=lambda p: p.stat().st_mtime, reverse=True)
    if not files:
        st.markdown('<div class="empty">Clips you check appear here, so you can show them again without '
                    "waiting.</div>", unsafe_allow_html=True)
    else:
        pick = st.selectbox("Clip", [f.name.replace("_events.csv", "") for f in files])
        show_video_results(Path("outputs") / f"{pick}_annotated.mp4",
                           pd.read_csv(Path("outputs") / f"{pick}_events.csv"), "saved")

# ---------- how ----------
with tab_how:
    a, b = st.columns(2, gap="large")
    with a:
        st.markdown("""
#### What happens to each frame
1. **Detect.** YOLO finds people, waiters, tables and tableware.
2. **Track.** ByteTrack keeps the same ID on each person between frames.
3. **Place.** Each table gets a zone. A person counts for the table whose zone covers at least half of
   their body (seated people are 70 to 100% inside, someone standing beside a table only 20 to 30%);
   a dish counts when its centre is inside. In videos, people who are walking are not counted.
4. **Decide.** The rules below turn people and dishes into a state.
5. **Steady.** A Free table becomes Occupied only after people stay 6 seconds; other changes need
   3 seconds. Someone walking past or stopping briefly is ignored.
""")
    with b:
        st.markdown("#### The rules")
        st.markdown(f"""
| People at the table | Dishes on it | Ticket |
|---|---|---|
| Yes | No | <b style="color:{config.STATE_HEX['Occupied']}">Occupied</b> |
| Yes | Yes | <b style="color:{config.STATE_HEX['Eating']}">Eating</b> |
| No | Yes, after a meal | <b style="color:{config.STATE_HEX['Needs cleaning']}">Needs cleaning</b> |
| No | Yes, nobody has eaten yet | <b style="color:{config.STATE_HEX['Free']}">Free</b> (table is set) |
| No | No | <b style="color:{config.STATE_HEX['Free']}">Free</b> |
""", unsafe_allow_html=True)
        st.markdown('<p class="note">Waiters are not counted, so serving an empty table does not make it '
                    "Occupied. A single photo has no history, so dishes with nobody there show as "
                    "Needs cleaning.</p>", unsafe_allow_html=True)
