"""
Shared data loading and metric logic for the Phase Two dashboards.

Both dashboards use this module, so they always show the same numbers:
  app.py           live Streamlit dashboard (reads MongoDB while the pipeline runs)
  build_static.py  static interactive page of a finished run (dashboard/index.html)

Every metric is computed from the per-flow `predictions` data, never by
averaging per-batch averages: a batch of 4,000 flows and a batch of 200 flows
must not count the same.
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd

PRED_COLS = ["flow_uid", "processed_at", "sent_at", "batch_id", "label", "true_target",
             "prediction", "prediction_label", "attack_probability", "correct", "latency_ms",
             "dst_port", "protocol", "flow_duration", "tot_fwd_pkts", "tot_bwd_pkts",
             "totlen_fwd_pkts", "totlen_bwd_pkts", "flow_byts_s", "flow_pkts_s"]
BATCH_COLS = ["batch_id", "processed_at", "rows", "inserted", "predicted_attacks",
              "predicted_benign", "accuracy", "latency_ms_avg", "latency_ms_p50",
              "latency_ms_p95", "latency_ms_max", "write_seconds"]
PROTOCOLS = {6: "TCP", 17: "UDP", 0: "HOPOPT/other"}


# ---------------------------------------------------------------- loading
def _tidy(pred: pd.DataFrame, batch: pd.DataFrame):
    pred = pred.copy()
    batch = batch.copy()
    for c in ("processed_at", "sent_at"):
        if c in pred:
            pred[c] = pd.to_datetime(pred[c], utc=True, errors="coerce")
    batch["processed_at"] = pd.to_datetime(batch["processed_at"], utc=True, errors="coerce")
    for c in ("true_target", "prediction", "batch_id", "dst_port", "protocol"):
        pred[c] = pd.to_numeric(pred[c], errors="coerce").fillna(-1).astype(int)
    for c in ("attack_probability", "latency_ms", "flow_duration", "tot_fwd_pkts", "tot_bwd_pkts",
              "totlen_fwd_pkts", "totlen_bwd_pkts", "flow_byts_s", "flow_pkts_s"):
        if c in pred:
            pred[c] = pd.to_numeric(pred[c], errors="coerce").astype(float)
    pred["label"] = pred["label"].astype(str).str.strip()
    if pred["correct"].dtype != bool:
        pred["correct"] = pred["correct"].astype(str).str.upper().isin(["TRUE", "1"])
    pred = pred.sort_values("processed_at").reset_index(drop=True)
    batch = batch.sort_values("batch_id").reset_index(drop=True)
    return pred, batch


def load_csv(folder: str):
    """Read predictions.csv and batch_metrics.csv written by phase2/export_to_csv.py."""
    pred = pd.read_csv(os.path.join(folder, "predictions.csv"))
    batch = pd.read_csv(os.path.join(folder, "batch_metrics.csv"))
    return _tidy(pred, batch)


def load_mongo(uri: str = "mongodb://localhost:27018", db_name: str = "ids", last_minutes: float | None = None):
    """Read the two collections written by phase2/stream_job.py.

    last_minutes keeps only flows processed in the last N minutes before the
    newest one, so the live dashboard stays fast while a long run grows.
    """
    from pymongo import MongoClient
    db = MongoClient(uri, serverSelectionTimeoutMS=5000)[db_name]
    query = {}
    if last_minutes:
        newest = db.predictions.find_one({}, {"processed_at": 1}, sort=[("processed_at", -1)])
        if newest:
            query = {"processed_at": {"$gte": newest["processed_at"] - pd.Timedelta(minutes=last_minutes)}}
    proj = {c: 1 for c in PRED_COLS if c != "flow_uid"}
    pred = pd.DataFrame(list(db.predictions.find(query, proj)))
    if pred.empty:
        return pd.DataFrame(columns=PRED_COLS), pd.DataFrame(columns=BATCH_COLS)
    pred = pred.rename(columns={"_id": "flow_uid"})
    batch = pd.DataFrame(list(db.batch_metrics.find(query, {"_id": 0})))
    if batch.empty:
        batch = pd.DataFrame(columns=BATCH_COLS)
    return _tidy(pred, batch)


# ---------------------------------------------------------------- metrics
def confusion(pred: pd.DataFrame, threshold: float = 0.5) -> dict:
    """Binary confusion counts with Attack as the positive class.

    A flow is flagged when attack_probability >= threshold. At 0.5 this is
    exactly the model's own `prediction` column.
    """
    flagged = pred["attack_probability"] >= threshold
    actual = pred["true_target"] == 1
    tp = int((flagged & actual).sum())
    fp = int((flagged & ~actual).sum())
    fn = int((~flagged & actual).sum())
    tn = int((~flagged & ~actual).sum())
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn}


def scores(c: dict) -> dict:
    n = c["tp"] + c["fp"] + c["fn"] + c["tn"]
    prec = c["tp"] / (c["tp"] + c["fp"]) if c["tp"] + c["fp"] else float("nan")
    rec = c["tp"] / (c["tp"] + c["fn"]) if c["tp"] + c["fn"] else float("nan")
    f1 = 2 * prec * rec / (prec + rec) if prec + rec and not np.isnan(prec + rec) else float("nan")
    fpr = c["fp"] / (c["fp"] + c["tn"]) if c["fp"] + c["tn"] else float("nan")
    acc = (c["tp"] + c["tn"]) / n if n else float("nan")
    return {"n": n, "accuracy": acc, "precision": prec, "recall": rec, "f1": f1, "fpr": fpr}


def per_class(pred: pd.DataFrame, threshold: float = 0.5) -> pd.DataFrame:
    """Detection rate per true label: recall for attack classes, true-negative rate for Benign."""
    flagged = pred["attack_probability"] >= threshold
    right = flagged == (pred["true_target"] == 1)
    out = (pd.DataFrame({"label": pred["label"], "right": right})
           .groupby("label")["right"].agg(flows="size", correct="sum").reset_index())
    out["missed"] = out["flows"] - out["correct"]
    out["rate"] = out["correct"] / out["flows"]
    return out.sort_values("flows", ascending=False).reset_index(drop=True)


def timeline(pred: pd.DataFrame, bucket_s: int = 10) -> pd.DataFrame:
    """Per time bucket (by processed_at): throughput, attacks, errors and per-flow latency percentiles."""
    if pred.empty:
        return pd.DataFrame()
    t = pred["processed_at"].dt.floor(f"{bucket_s}s")
    g = pred.assign(t=t, attack=pred["true_target"] == 1, flagged=pred["prediction"] == 1,
                    wrong=~pred["correct"].astype(bool)).groupby("t")
    out = g.agg(flows=("label", "size"), attacks=("attack", "sum"), flagged=("flagged", "sum"),
                errors=("wrong", "sum"),
                lat_p50=("latency_ms", lambda s: s.quantile(0.5)),
                lat_p95=("latency_ms", lambda s: s.quantile(0.95))).reset_index()
    out["flows_per_s"] = out["flows"] / bucket_s
    return out


def threshold_curve(pred: pd.DataFrame, steps=None) -> pd.DataFrame:
    steps = np.round(np.arange(0.05, 0.951, 0.01), 2) if steps is None else steps
    rows = []
    for t in steps:
        s = scores(confusion(pred, float(t)))
        rows.append({"threshold": t, **s})
    return pd.DataFrame(rows)
