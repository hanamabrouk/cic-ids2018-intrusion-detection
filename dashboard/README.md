# Phase Two dashboards

These replace the earlier Power BI report (`bigdata final.pbix`). Two views,
one set of formulas (`ids_metrics.py`), so they always agree:

| File | What it is | When to use it |
|---|---|---|
| `app.py` | Live Streamlit dashboard, reads MongoDB directly, refreshes every few seconds | While `stream_job.py` and `producer.py` are running |
| `index.html` | Self-contained interactive page of the recorded run (Dec 10 2026, 289,272 flows) | Reports, the discussion, GitHub Pages; opens from disk, no server |
| `build_static.py` | Rebuilds `index.html` from a run | After a new run |
| `ids_metrics.py` | Loading + metric logic shared by both | |

## Live dashboard

```bash
pip install -r dashboard/requirements.txt
cd dashboard
streamlit run app.py          # http://localhost:8501
```

Sidebar: MongoDB URI (default `mongodb://localhost:27018`, as in `docker-compose.yml`),
time window, auto-refresh, alert threshold. Pick **CSV folder** to open the files
written by `phase2/export_to_csv.py` instead.

## Static page

Open `dashboard/index.html` in a browser. Filters at the top (time range, true class,
alert threshold) apply to every panel; dragging across the throughput chart also sets
the time range. Every chart has a **Table** button with its numbers.

To rebuild it from a new run:

```bash
cd phase2 && python export_to_csv.py --once && cd ..
python dashboard/build_static.py              # or: --mongo mongodb://localhost:27018
```

## Panels

- KPIs: flows, attack share, flagged flows, precision, recall, F1, accuracy, false alarms (FPR), missed attacks, latency p50/p95
- Throughput over time, by true label
- End-to-end latency (producer send → MongoDB write) over time, p50 and p95
- Confusion matrix at the chosen threshold
- Detection rate per class (recall for attacks, true-negative rate for Benign)
- Precision / recall / F1 across thresholds 0.05–0.95
- Attack-probability distribution by true class
- Micro-batch size vs p95 latency
- Traffic by destination port (context only: not a model input)
- Misclassified flows, most confident mistakes first

## How the numbers are computed (pitfalls these dashboards avoid)

- Every rate is computed from the per-flow `predictions` collection. Averaging the
  per-batch `accuracy` column gives 99.914 %; the true accuracy over all flows is
  99.904 %, because batches range from 178 to 4,611 flows.
- Accuracy alone is misleading here: 83 % of flows are benign. Precision, recall,
  false alarms and missed attacks are shown next to it.
- Times are UTC (`processed_at` as written by `stream_job.py`), bucketed every 10 s.
  The whole run lasts 24 minutes, so a Year/Quarter/Month/Day date hierarchy collapses
  it into a single point.
- A flow counts as flagged when `attack_probability >= threshold`; at 0.50 this is
  exactly the model's own `prediction`.
- `dst_port` is shown for context only: the model was trained without it because
  every attack flow in these two days targets port 80.

## Results of the recorded run (threshold 0.50)

| Metric | Value |
|---|---|
| Flows scored | 289,272 (50,050 attacks) |
| Precision / recall (attack) | 99.69 % / 99.75 % |
| F1 (attack) | 0.9972 |
| False alarms / missed attacks | 154 / 125 |
| Latency p50 / p95 | 5.7 s / 18.8 s |
| Weakest class | DoS attacks-Slowloris, 99.48 % (10 of 1,936 missed) |
