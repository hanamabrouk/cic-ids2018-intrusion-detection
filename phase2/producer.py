"""
Kafka producer: replays the held-out CIC-IDS2018 flows as "live traffic".

Reads data/stream_source/*.csv (written by train_model.py) row by row and
publishes each flow as a JSON message to a Kafka topic at a fixed rate.

Each message:
  key   = flow_uid
  value = {"flow_uid": ..., "label": ..., "dst_port": ..., "protocol": ...,
           <76 model features>..., "sent_at": <epoch ms>}

`label` is the ground truth. The streaming job does NOT use it as a feature;
it is kept so the dashboard can show whether each prediction was right.
`sent_at` lets the streaming job measure end-to-end latency.

Usage:
  python producer.py                      # 200 flows/s, whole file
  python producer.py --rate 1000 --limit 50000
  python producer.py --rate 0             # as fast as possible
"""
import argparse
import csv
import glob
import json
import signal
import sys
import time

from confluent_kafka import Producer

TEXT_COLS = {"label", "flow_uid"}


def parse_args():
    p = argparse.ArgumentParser(description="Replay CIC-IDS2018 flows into Kafka.")
    p.add_argument("--bootstrap", default="localhost:9092", help="Kafka bootstrap servers")
    p.add_argument("--topic", default="flows", help="Kafka topic to publish to")
    p.add_argument("--source", default="data/stream_source", help="folder with the stream CSV")
    p.add_argument("--rate", type=float, default=200.0,
                   help="flows per second (0 = no limit)")
    p.add_argument("--limit", type=int, default=0, help="stop after N flows (0 = all)")
    return p.parse_args()


def to_value(col, raw):
    if col in TEXT_COLS:
        return raw
    if raw is None or raw == "":
        return None
    try:
        v = float(raw)
    except ValueError:
        return None
    return int(v) if col in ("dst_port", "protocol") else v


def main():
    args = parse_args()

    files = sorted(glob.glob(f"{args.source}/*.csv"))
    if not files:
        sys.exit(f"No CSV files found in {args.source}. Run train_model.py first.")

    producer = Producer({
        "bootstrap.servers": args.bootstrap,
        "linger.ms": 20,               # small batches: good throughput, low latency
        "compression.type": "lz4",
        "acks": "1",
    })

    stats = {"delivered": 0, "failed": 0}

    def on_delivery(err, _msg):
        if err is not None:
            stats["failed"] += 1
            if stats["failed"] <= 5:
                print(f"Delivery failed: {err}", file=sys.stderr)
        else:
            stats["delivered"] += 1

    stopping = {"flag": False}
    signal.signal(signal.SIGINT, lambda *_: stopping.__setitem__("flag", True))

    interval = 1.0 / args.rate if args.rate > 0 else 0.0
    sent = 0
    t_start = time.perf_counter()
    next_report = t_start + 5
    print(f"Publishing to '{args.topic}' on {args.bootstrap} at "
          f"{'max' if not interval else f'{args.rate:g}'} flows/s "
          f"({'all rows' if not args.limit else f'{args.limit} rows'}). Ctrl+C to stop.")

    for path in files:
        with open(path, newline="") as f:
            for row in csv.DictReader(f):
                if stopping["flag"] or (args.limit and sent >= args.limit):
                    break

                record = {k: to_value(k, v) for k, v in row.items()}
                record["sent_at"] = int(time.time() * 1000)

                while True:
                    try:
                        producer.produce(args.topic, key=record["flow_uid"],
                                         value=json.dumps(record), on_delivery=on_delivery)
                        break
                    except BufferError:          # local queue full: let it drain
                        producer.poll(0.1)
                producer.poll(0)
                sent += 1

                # pace to the target rate
                if interval:
                    target = t_start + sent * interval
                    delay = target - time.perf_counter()
                    if delay > 0:
                        time.sleep(delay)

                now = time.perf_counter()
                if now >= next_report:
                    print(f"  sent {sent:,}  delivered {stats['delivered']:,}  "
                          f"failed {stats['failed']}  ({sent / (now - t_start):,.0f} flows/s)")
                    next_report = now + 5

    print("Flushing...")
    producer.flush(30)
    elapsed = time.perf_counter() - t_start
    print(f"Done: sent {sent:,}, delivered {stats['delivered']:,}, failed {stats['failed']} "
          f"in {elapsed:.1f}s ({sent / elapsed:,.0f} flows/s).")
    if stats["failed"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
