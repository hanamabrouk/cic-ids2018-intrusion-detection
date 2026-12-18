"""
Live Phase Two dashboard (replaces the Power BI report).

Reads MongoDB directly while the pipeline runs and refreshes itself, so there
is no CSV export step and no manual Refresh button:

  producer.py -> Kafka -> stream_job.py -> MongoDB (ids.predictions, ids.batch_metrics) -> this app

Run (Kafka + MongoDB containers up, stream_job.py and producer.py running):
  cd dashboard
  streamlit run app.py
  # open http://localhost:8501

It can also read the CSVs written by phase2/export_to_csv.py (pick "CSV folder"
in the sidebar), e.g. to look at a finished run without Docker.
"""
import os

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import ids_metrics as m

HERE = os.path.dirname(os.path.abspath(__file__))
BENIGN_C, ATTACK_C, THIRD_C = "#257de0", "#f47230", "#00b894"   # validated categorical slots 1-3
SEQ = [[0, "#cce3fd"], [1, "#0e3d7e"]]

st.set_page_config(page_title="CIC-IDS2018 · live IDS dashboard", layout="wide")

# ------------------------------------------------------------------ sidebar
with st.sidebar:
    st.header("Data source")
    source = st.radio("Read from", ["MongoDB (live)", "CSV folder"], label_visibility="collapsed")
    if source.startswith("Mongo"):
        uri = st.text_input("MongoDB URI", "mongodb://localhost:27018")
        db_name = st.text_input("Database", "ids")
        window = st.selectbox("Time window", ["Last 5 min", "Last 15 min", "Last 60 min", "Whole run"], index=3)
        refresh = st.selectbox("Auto-refresh", ["5 s", "10 s", "30 s", "Off"], index=0)
    else:
        csv_dir = st.text_input("Folder with predictions.csv and batch_metrics.csv", HERE)
        window, refresh = "Whole run", "Off"
    st.header("Filters")
    threshold = st.slider("Alert threshold on attack probability", 0.05, 0.95, 0.50, 0.01,
                          help="0.50 is the model's own decision. Lower catches more attacks but raises more false alarms.")

minutes = {"Last 5 min": 5, "Last 15 min": 15, "Last 60 min": 60}.get(window)
run_every = None if refresh == "Off" else int(refresh.split()[0])


@st.cache_data(ttl=3, show_spinner=False)
def load(src, a, b, mins):
    if src.startswith("Mongo"):
        return m.load_mongo(a, b, mins)
    return m.load_csv(a)


def layout(fig, height=320, **kw):
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=10, b=10), showlegend=kw.pop("showlegend", True),
                      legend=dict(orientation="h", y=1.08, x=0), hovermode=kw.pop("hovermode", "closest"),
                      plot_bgcolor="rgba(0,0,0,0)", **kw)
    return fig


@st.fragment(run_every=run_every)
def dashboard():
    try:
        pred, batch = load(source, uri if source.startswith("Mongo") else csv_dir,
                           db_name if source.startswith("Mongo") else None, minutes)
    except Exception as e:                                   # MongoDB down, wrong folder, ...
        st.error(f"Could not read data: {e}")
        return
    if pred.empty:
        st.info("No predictions yet. Start stream_job.py, then producer.py.")
        return

    st.title("CIC-IDS2018 · streaming intrusion detection")
    t_first, t_last = pred["processed_at"].min(), pred["processed_at"].max()
    st.caption(f"{t_first:%Y-%m-%d %H:%M:%S}–{t_last:%H:%M:%S} UTC · {len(pred):,} flows · "
               f"{pred['batch_id'].nunique():,} micro-batches · {window.lower()}"
               + ("" if run_every is None else f" · refreshes every {run_every} s"))

    labels = pred["label"].value_counts().index.tolist()
    chosen = st.multiselect("True class", labels, default=labels)
    pred = pred[pred["label"].isin(chosen)]
    if pred.empty:
        st.warning("No flows for the selected classes.")
        return

    c = m.confusion(pred, threshold)
    s = m.scores(c)
    secs = max((t_last - t_first).total_seconds(), 1)
    lat = pred["latency_ms"] / 1000
    attacks = c["tp"] + c["fn"]

    k = st.columns(5)
    k[0].metric("Flows scored", f"{s['n']:,}", f"{s['n'] / secs:,.0f} flows/s", delta_color="off")
    k[1].metric("Attacks in traffic", f"{attacks:,}", f"{attacks / s['n']:.1%} of flows", delta_color="off")
    k[2].metric("Flagged as attack", f"{c['tp'] + c['fp']:,}", f"threshold {threshold:.2f}", delta_color="off")
    has_benign = c["fp"] + c["tn"] > 0          # with attack classes only, a false alarm is impossible
    k[3].metric("Precision", f"{s['precision']:.2%}" if has_benign and not np.isnan(s["precision"]) else "—",
                None if has_benign else "n/a: no benign flows selected", delta_color="off")
    k[4].metric("Recall", f"{s['recall']:.2%}" if not np.isnan(s["recall"]) else "—")
    k = st.columns(5)
    k[0].metric("F1 (attack)", f"{s['f1']:.4f}" if not np.isnan(s["f1"]) else "—",
                f"accuracy {s['accuracy']:.3%}", delta_color="off")
    k[1].metric("False alarms", f"{c['fp']:,}" if has_benign else "—",
                f"FPR {s['fpr']:.3%}" if has_benign else "n/a: no benign flows selected",
                delta_color="off")
    k[2].metric("Missed attacks", f"{c['fn']:,}", f"{c['fn'] / attacks:.2%} of attacks" if attacks else None,
                delta_color="off")
    k[3].metric("Latency p50", f"{lat.quantile(.5):.1f} s")
    k[4].metric("Latency p95", f"{lat.quantile(.95):.1f} s")

    tl = m.timeline(pred, 10)
    a, b = st.columns(2)
    with a:
        st.subheader("Throughput")
        st.caption("Flows scored per second, per 10 s window (by true label).")
        fig = go.Figure([
            go.Bar(x=tl["t"], y=(tl["flows"] - tl["attacks"]) / 10, name="Benign", marker_color=BENIGN_C,
                   hovertemplate="%{y:.1f} flows/s"),
            go.Bar(x=tl["t"], y=tl["attacks"] / 10, name="Attack", marker_color=ATTACK_C,
                   hovertemplate="%{y:.1f} flows/s")])
        st.plotly_chart(layout(fig, barmode="stack", bargap=0.08, hovermode="x unified",
                               yaxis_title="flows / s"), width="stretch")
    with b:
        st.subheader("End-to-end latency")
        st.caption("Producer send → MongoDB write, per-flow percentiles per 10 s window.")
        fig = go.Figure([
            go.Scatter(x=tl["t"], y=tl["lat_p95"] / 1000, name="p95", line=dict(color=ATTACK_C, width=2)),
            go.Scatter(x=tl["t"], y=tl["lat_p50"] / 1000, name="p50", line=dict(color=BENIGN_C, width=2))])
        st.plotly_chart(layout(fig, hovermode="x unified", yaxis_title="seconds", yaxis_rangemode="tozero"),
                        width="stretch")

    a, b = st.columns(2)
    with a:
        st.subheader("Confusion matrix")
        st.caption(f"Attack is the positive class; threshold {threshold:.2f}.")
        z = [[c["fn"], c["tp"]], [c["tn"], c["fp"]]]
        names = [["Missed attacks (FN)", "Caught attacks (TP)"], ["Correct benign (TN)", "False alarms (FP)"]]
        zl = np.log10(np.array(z) + 1)
        fig = go.Figure(go.Heatmap(z=zl, x=["Predicted benign", "Predicted attack"], y=["True attack", "True benign"],
                                   colorscale=SEQ, showscale=False, xgap=2, ygap=2, hoverinfo="skip"))
        top = zl.max() or 1
        for i in range(2):
            for j in range(2):
                fig.add_annotation(x=j, y=i, showarrow=False, text=f"<b>{z[i][j]:,}</b><br>{names[i][j]}",
                                   font=dict(color="#ffffff" if zl[i][j] / top > 0.55 else "#191919", size=14))
        st.plotly_chart(layout(fig, showlegend=False), width="stretch")
    with b:
        st.subheader("Detection rate by class")
        st.caption("Share of each true class labelled correctly (recall for attacks, TNR for Benign).")
        pc = m.per_class(pred, threshold).sort_values("flows")
        fig = go.Figure(go.Bar(
            y=pc["label"], x=pc["rate"] * 100, orientation="h",
            marker_color=[BENIGN_C if l.lower() == "benign" else ATTACK_C for l in pc["label"]],
            text=[f"{r:.2%} · {w:,} wrong of {n:,}" for r, w, n in zip(pc["rate"], pc["missed"], pc["flows"])],
            textposition="inside", insidetextanchor="end", textfont_color="#ffffff",
            hovertemplate="%{y}: %{x:.3f}%<extra></extra>"))
        lo = min(95, pc["rate"].min() * 100 - 0.5)
        st.plotly_chart(layout(fig, showlegend=False, xaxis_range=[lo, 100.05], xaxis_ticksuffix="%",
                               xaxis_title="% correct (axis starts above 0)"), width="stretch")

    a, b = st.columns(2)
    with a:
        st.subheader("Precision, recall and F1 by threshold")
        cur = m.threshold_curve(pred)
        fig = go.Figure([go.Scatter(x=cur["threshold"], y=cur[col] * 100, name=n, line=dict(color=col_c, width=2, dash=d))
                         for col, n, col_c, d in [("precision", "Precision", BENIGN_C, None),
                                                  ("recall", "Recall", ATTACK_C, None),
                                                  ("f1", "F1", THIRD_C, "dot")]])
        fig.add_vline(x=threshold, line_dash="dash", line_color="#8a8a8a")
        st.plotly_chart(layout(fig, hovermode="x unified", xaxis_title="alert threshold",
                               yaxis_ticksuffix="%", yaxis_title="% (axis starts above 0)"), width="stretch")
    with b:
        st.subheader("Attack probability by true class")
        bins = np.linspace(0, 1, 21)
        fig = go.Figure()
        for name, mask, col in [("Benign", pred["true_target"] == 0, BENIGN_C), ("Attack", pred["true_target"] == 1, ATTACK_C)]:
            h, _ = np.histogram(pred.loc[mask, "attack_probability"], bins=bins)
            fig.add_bar(x=bins[:-1] + 0.025, y=np.where(h > 0, h, np.nan), name=name, marker_color=col)
        fig.add_vline(x=threshold, line_dash="dash", line_color="#8a8a8a")
        st.plotly_chart(layout(fig, barmode="group", yaxis_type="log", yaxis_title="flows (log)",
                               xaxis_title="attack probability", xaxis_range=[0, 1]), width="stretch")

    a, b = st.columns(2)
    with a:
        st.subheader("Micro-batches: size vs latency")
        st.caption("One dot per Spark micro-batch. Bigger batches wait longer.")
        if not batch.empty:
            bb = batch[batch["batch_id"].isin(pred["batch_id"].unique())]
            fig = go.Figure(go.Scatter(x=bb["rows"], y=bb["latency_ms_p95"] / 1000, mode="markers",
                                       marker=dict(color=BENIGN_C, size=8, opacity=0.75),
                                       customdata=bb[["batch_id", "write_seconds"]],
                                       hovertemplate="batch %{customdata[0]}: %{x:,} flows, p95 %{y:.1f} s, "
                                                     "write %{customdata[1]:.2f} s<extra></extra>"))
            st.plotly_chart(layout(fig, showlegend=False, xaxis_title="flows in micro-batch",
                                   yaxis_title="p95 latency (s)"), width="stretch")
    with b:
        st.subheader("Traffic by destination port")
        st.caption("Context only: dst_port is not a model input (every attack in these days hits port 80).")
        top = pred["dst_port"].value_counts().index[:8]
        port = pred["dst_port"].where(pred["dst_port"].isin(top), -1).map(lambda p: "other" if p == -1 else str(p))
        pt = (pd.crosstab(port, pred["true_target"]).reindex(columns=[0, 1], fill_value=0)
              .assign(total=lambda d: d[0] + d[1]).sort_values("total"))
        fig = go.Figure([go.Bar(y=pt.index, x=pt[0], name="Benign", orientation="h", marker_color=BENIGN_C),
                         go.Bar(y=pt.index, x=pt[1], name="Attack", orientation="h", marker_color=ATTACK_C)])
        st.plotly_chart(layout(fig, barmode="stack", xaxis_title="flows"), width="stretch")

    st.subheader("Misclassified flows")
    flagged = pred["attack_probability"] >= threshold
    wrong = pred[flagged != (pred["true_target"] == 1)].copy()
    wrong["error"] = np.where(wrong["true_target"] == 1, "missed attack", "false alarm")
    wrong["confidence_gap"] = (wrong["attack_probability"] - threshold).abs()
    st.caption(f"{len(wrong):,} flows labelled wrongly at threshold {threshold:.2f}; most confident mistakes first.")
    st.dataframe(wrong.sort_values("confidence_gap", ascending=False)[
        ["processed_at", "batch_id", "label", "error", "attack_probability", "dst_port", "protocol",
         "flow_duration", "tot_fwd_pkts", "tot_bwd_pkts", "totlen_fwd_pkts", "totlen_bwd_pkts"]].head(500),
        width="stretch", hide_index=True)


dashboard()
