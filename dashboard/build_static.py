"""
Builds dashboard/index.html: a self-contained, interactive dashboard of one
finished streaming run. It opens straight from disk or GitHub Pages; no server,
MongoDB or Power BI needed.

The page gets compact aggregates, not 289k raw rows:
  * flow counts per (10-second bucket, true label, attack probability)  -> every
    KPI, confusion matrix, per-class rate and threshold curve is recomputed
    exactly in the browser for any time range, class filter and threshold
  * per-flow latency counts per (bucket, label, 250 ms bin)                  -> latency
    percentiles (to 0.25 s) for the selected range
  * flows per (bucket, destination port, label)                         -> port panel
  * the micro-batch table                                               -> batch panel
  * the individual flows that are misclassified at 0.5 or sit between
    0.05 and 0.95 probability                                           -> error table

Usage (after phase2/export_to_csv.py --once, or straight from MongoDB):
  python build_static.py                          # reads dashboard/predictions.csv
  python build_static.py --csv-dir /some/folder
  python build_static.py --mongo mongodb://localhost:27018
"""
import argparse
import json
import os
from datetime import datetime, timezone

import numpy as np

import ids_metrics as m

HERE = os.path.dirname(os.path.abspath(__file__))
BUCKET_S = 10
LAT_BIN_MS = 250
TOP_PORTS = 8
T_MIN, T_MAX = 0.05, 0.95       # threshold slider range in the page


def build(pred, batch):
    t0 = pred["processed_at"].min().floor(f"{BUCKET_S}s")
    bk = ((pred["processed_at"] - t0).dt.total_seconds() // BUCKET_S).astype(int)
    labels = pred["label"].value_counts().index.tolist()
    li = pred["label"].map({l: i for i, l in enumerate(labels)}).astype(int)
    p4 = np.rint(pred["attack_probability"].fillna(0).to_numpy() * 10000).astype(int)

    cube = (pred.assign(b=bk, li=li, p=p4).groupby(["b", "li", "p"]).size()
            .reset_index().to_numpy().tolist())

    lat_bin = (pred["latency_ms"].fillna(0) // LAT_BIN_MS).astype(int)
    lat = pred.assign(b=bk, li=li, l=lat_bin).groupby(["b", "li", "l"]).size().reset_index().to_numpy().tolist()

    top = pred["dst_port"].value_counts().index[:TOP_PORTS].tolist()
    port_names = [str(p) for p in top] + ["other"]
    gi = pred["dst_port"].map({p: i for i, p in enumerate(top)}).fillna(len(top)).astype(int)
    ports = pred.assign(b=bk, g=gi, li=li).groupby(["b", "g", "li"]).size().reset_index().to_numpy().tolist()
    port_proto = {str(p): m.PROTOCOLS.get(int(pred.loc[pred.dst_port == p, "protocol"].mode()[0]), "?")
                  for p in top}

    b_bk = ((batch["processed_at"] - t0).dt.total_seconds() // BUCKET_S).astype(int)
    batches = [[int(r.batch_id), int(b), int(r.rows), round(float(r.accuracy), 5),
                float(r.latency_ms_p50), float(r.latency_ms_p95), float(r.latency_ms_max),
                float(r.write_seconds)] for r, b in zip(batch.itertuples(), b_bk)]

    prob = pred["attack_probability"]
    keep = (~pred["correct"]) | prob.between(T_MIN, T_MAX)
    sub = pred[keep]
    flows = [[round((r.processed_at - t0).total_seconds(), 1), int(r.batch_id), int(l), int(p),
              int(r.dst_port), int(r.protocol), round(r.flow_duration / 1000, 1),
              int(r.tot_fwd_pkts), int(r.tot_bwd_pkts), int(r.totlen_fwd_pkts + r.totlen_bwd_pkts)]
             for r, l, p in zip(sub.itertuples(), li[keep], p4[keep])]

    sent_span = (pred["sent_at"].max() - pred["sent_at"].min()).total_seconds()
    meta = {
        "t0": t0.isoformat(), "bucket_s": BUCKET_S, "n_buckets": int(bk.max()) + 1,
        "lat_bin_ms": LAT_BIN_MS, "t_min": T_MIN, "t_max": T_MAX,
        "labels": labels, "ports": port_names, "port_proto": port_proto,
        "first": pred["processed_at"].min().isoformat(), "last": pred["processed_at"].max().isoformat(),
        "flows": int(len(pred)), "batches": int(len(batch)),
        "send_rate": round(len(pred) / sent_span, 1) if sent_span else None,
        "built": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
    }
    return {"meta": meta, "cube": cube, "lat": lat, "ports": ports, "batches": batches, "flows": flows}


def main():
    ap = argparse.ArgumentParser(description="Build the static dashboard page from a finished run.")
    ap.add_argument("--csv-dir", default=HERE, help="folder with predictions.csv and batch_metrics.csv")
    ap.add_argument("--mongo", help="read MongoDB instead, e.g. mongodb://localhost:27018")
    ap.add_argument("--db", default="ids")
    ap.add_argument("--out", default=os.path.join(HERE, "index.html"))
    args = ap.parse_args()

    pred, batch = m.load_mongo(args.mongo, args.db) if args.mongo else m.load_csv(args.csv_dir)
    if pred.empty:
        raise SystemExit("No predictions found; run the pipeline first.")
    data = build(pred, batch)
    template = open(os.path.join(HERE, "static_template.html"), encoding="utf-8").read()
    payload = json.dumps(data, separators=(",", ":")).replace("</", "<\\/")
    html = template.replace("/*__DATA__*/null", payload)
    with open(args.out, "w", encoding="utf-8") as f:
        f.write(html)
    c = m.confusion(pred)
    print(f"Wrote {args.out} ({len(html) / 1e6:.2f} MB): {len(pred):,} flows, {len(batch)} batches, "
          f"accuracy {m.scores(c)['accuracy']:.4%}, FP {c['fp']}, FN {c['fn']}")


if __name__ == "__main__":
    main()
