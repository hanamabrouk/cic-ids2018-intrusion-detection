r"""
Exports the MongoDB results to CSV files that Power BI can read.

Power BI Desktop's MongoDB connector only works with MongoDB Atlas (cloud),
so for the local container we copy the two collections to CSV every few
seconds. In Power BI: Get Data -> Text/CSV, then click Refresh to update.

  ids.predictions   -> <out>/predictions.csv     (one row per flow)
  ids.batch_metrics -> <out>/batch_metrics.csv   (one row per micro-batch)

Times are written in UTC as "YYYY-MM-DD HH:MM:SS.fff".

Usage:
  python export_to_csv.py                 # every 5 s until Ctrl+C
  python export_to_csv.py --once          # one export, then exit
  python export_to_csv.py --every 10 --out /some/other/folder

Output goes to cic-ids2018/dashboard/ by default. In Power BI open it as
  \\wsl.localhost\Ubuntu\home\hanamabrouk\projects\cic-ids2018\dashboard\predictions.csv
"""
import argparse
import csv
import os
import time
from datetime import datetime

from pymongo import MongoClient

# cic-ids2018/ (the folder that holds phase1, phase2 and dashboard)
PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

PRED_COLS = ["flow_uid", "processed_at", "sent_at", "batch_id", "label", "true_target",
             "prediction", "prediction_label", "attack_probability", "correct", "latency_ms",
             "dst_port", "protocol", "flow_duration", "tot_fwd_pkts", "tot_bwd_pkts",
             "totlen_fwd_pkts", "totlen_bwd_pkts", "flow_byts_s", "flow_pkts_s"]
BATCH_COLS = ["batch_id", "processed_at", "rows", "inserted", "predicted_attacks",
              "predicted_benign", "accuracy", "latency_ms_avg", "latency_ms_p50",
              "latency_ms_p95", "latency_ms_max", "write_seconds"]


def fmt(v):
    if isinstance(v, datetime):
        return v.strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]
    if isinstance(v, bool):
        return "TRUE" if v else "FALSE"
    return "" if v is None else v


def write_csv(path, cols, docs):
    """Write to a temp file, then swap it in, so Power BI never reads a half-written file."""
    tmp = path + ".tmp"
    n = 0
    with open(tmp, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(cols)
        for d in docs:
            if "_id" in d and "flow_uid" in cols:
                d["flow_uid"] = d["_id"]
            w.writerow([fmt(d.get(c)) for c in cols])
            n += 1
    for attempt in range(10):
        try:
            os.replace(tmp, path)
            return n
        except PermissionError:          # Power BI is reading the file right now: retry
            time.sleep(0.5)
    print(f"  could not replace {path} (file in use); will retry next round")
    return n


def main():
    p = argparse.ArgumentParser(description="Export MongoDB results to CSV for Power BI.")
    p.add_argument("--mongo-uri", default="mongodb://localhost:27018")
    p.add_argument("--db", default="ids")
    p.add_argument("--out", default=os.path.join(PROJECT_DIR, "dashboard"),
                   help="output folder (default: <project>/dashboard, next to phase1 and phase2; "
                        "in Windows: \\\\wsl.localhost\\Ubuntu\\home\\hanamabrouk\\projects\\cic-ids2018\\dashboard)")
    p.add_argument("--every", type=float, default=5.0, help="seconds between exports")
    p.add_argument("--once", action="store_true", help="export once and exit")
    args = p.parse_args()

    os.makedirs(args.out, exist_ok=True)
    db = MongoClient(args.mongo_uri, serverSelectionTimeoutMS=8000)[args.db]
    pred_path = os.path.join(args.out, "predictions.csv")
    batch_path = os.path.join(args.out, "batch_metrics.csv")
    print(f"Exporting {args.mongo_uri}/{args.db} -> {args.out}"
          + ("" if args.once else f" every {args.every:g}s (Ctrl+C to stop)"))

    try:
        while True:
            t0 = time.time()
            n_pred = write_csv(pred_path, PRED_COLS,
                               db.predictions.find({}, {c: 1 for c in PRED_COLS}).sort("processed_at", 1))
            n_batch = write_csv(batch_path, BATCH_COLS,
                                db.batch_metrics.find({}, {"_id": 0}).sort("batch_id", 1))
            print(f"{datetime.now():%H:%M:%S}  predictions.csv: {n_pred:,} rows | "
                  f"batch_metrics.csv: {n_batch:,} rows  ({time.time() - t0:.1f}s)")
            if args.once:
                break
            time.sleep(max(0.0, args.every - (time.time() - t0)))
    except KeyboardInterrupt:
        print("Stopped.")


if __name__ == "__main__":
    main()
