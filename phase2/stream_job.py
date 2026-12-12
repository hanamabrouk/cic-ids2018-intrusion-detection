"""
Spark Structured Streaming job: Kafka -> MLlib random forest -> MongoDB.

  Kafka topic `flows` (JSON from producer.py)
    -> parse JSON into the 76 model features (+ label, dst_port, protocol, sent_at)
    -> rebuild the engineered columns total_packets and log_duration
       exactly as train_model.py does
    -> models/rf_pipeline (Imputer -> VectorAssembler -> RandomForest)
    -> foreachBatch: write one document per flow to MongoDB `ids.predictions`
       and one summary document per micro-batch to `ids.batch_metrics`

The label is never used as a model input. It is carried through so the
dashboard can show whether each prediction was right.

Usage (Kafka and MongoDB containers running):
  python stream_job.py                       # read new messages only
  python stream_job.py --starting-offsets earliest
  python stream_job.py --reset               # wipe checkpoint + Mongo collections first
"""
import argparse
import json
import shutil
import time
from datetime import datetime, timezone

from pymongo import MongoClient, ASCENDING, DESCENDING
from pymongo.errors import BulkWriteError
from pyspark.ml import PipelineModel
from pyspark.ml.functions import vector_to_array
from pyspark.sql import SparkSession, functions as F
from pyspark.sql.types import (DoubleType, IntegerType, LongType, StringType,
                               StructField, StructType)

KAFKA_PACKAGE = "org.apache.spark:spark-sql-kafka-0-10_2.13:4.0.3"   # must match pyspark 4.0.3 / Scala 2.13
CHECKPOINT = "checkpoints/stream_job"

# a handful of raw features kept in Mongo for the dashboard (the rest stay in Kafka)
KEEP_FEATURES = ["flow_duration", "tot_fwd_pkts", "tot_bwd_pkts", "totlen_fwd_pkts",
                 "totlen_bwd_pkts", "flow_byts_s", "flow_pkts_s"]


def parse_args():
    p = argparse.ArgumentParser(description="Score Kafka flows with the RF model and store results in MongoDB.")
    p.add_argument("--bootstrap", default="localhost:9092")
    p.add_argument("--topic", default="flows")
    p.add_argument("--mongo-uri", default="mongodb://localhost:27018")
    p.add_argument("--db", default="ids")
    p.add_argument("--starting-offsets", default="latest", choices=["latest", "earliest"],
                   help="where to start when there is no checkpoint yet")
    p.add_argument("--trigger", default="2 seconds", help="micro-batch interval")
    p.add_argument("--max-per-batch", type=int, default=5000, help="max Kafka messages per micro-batch")
    p.add_argument("--reset", action="store_true",
                   help="delete the checkpoint and the Mongo collections before starting")
    return p.parse_args()


def build_schema(features, meta):
    fields = [StructField("flow_uid", StringType()), StructField("label", StringType()),
              StructField("sent_at", LongType())]
    fields += [StructField(c, IntegerType()) for c in meta]
    fields += [StructField(c, DoubleType()) for c in features]
    return StructType(fields)


def main():
    args = parse_args()
    cfg = json.load(open("models/features.json"))
    features, meta = cfg["features"], cfg.get("meta", [])

    # ---------- MongoDB ----------
    mongo = MongoClient(args.mongo_uri, serverSelectionTimeoutMS=8000)
    mongo.server_info()                                   # fail fast if MongoDB is down
    db = mongo[args.db]
    if args.reset:
        db.predictions.drop()
        db.batch_metrics.drop()
        shutil.rmtree(CHECKPOINT, ignore_errors=True)
        print("Reset: dropped Mongo collections and removed the checkpoint.")
    db.predictions.create_index([("processed_at", DESCENDING)])
    db.predictions.create_index([("prediction_label", ASCENDING)])
    db.predictions.create_index([("label", ASCENDING)])
    db.batch_metrics.create_index([("batch_id", ASCENDING)], unique=True)

    # ---------- Spark ----------
    spark = (SparkSession.builder.master("local[4]").appName("IDS-Stream")
             .config("spark.jars.packages", KAFKA_PACKAGE)
             .config("spark.driver.memory", "2g")
             .config("spark.sql.shuffle.partitions", "4")
             .getOrCreate())
    spark.sparkContext.setLogLevel("ERROR")

    model = PipelineModel.load("models/rf_pipeline")

    raw = (spark.readStream.format("kafka")
           .option("kafka.bootstrap.servers", args.bootstrap)
           .option("subscribe", args.topic)
           .option("startingOffsets", args.starting_offsets)
           .option("maxOffsetsPerTrigger", args.max_per_batch)
           .option("failOnDataLoss", "false")
           .load())

    flows = (raw.select(F.from_json(F.col("value").cast("string"), build_schema(features, meta)).alias("j"),
                        (F.col("timestamp").cast("double") * 1000).cast("long").alias("kafka_ts"))
                .select("j.*", "kafka_ts"))

    # engineered columns: same formulas as train_model.py
    flows = (flows.withColumn("total_packets", F.col("tot_fwd_pkts") + F.col("tot_bwd_pkts"))
                  .withColumn("log_duration",
                              F.when(F.col("flow_duration") >= 0, F.log1p("flow_duration"))))

    scored = model.transform(flows)

    out = scored.select(
        "flow_uid", "label", *meta, *KEEP_FEATURES,
        F.when(F.lower(F.trim("label")) == "benign", 0).otherwise(1).alias("true_target"),
        F.col("prediction").cast("int").alias("prediction"),
        F.when(F.col("prediction") == 1, "Attack").otherwise("Benign").alias("prediction_label"),
        F.round(vector_to_array("probability")[1], 4).alias("attack_probability"),
        "sent_at", "kafka_ts",
    )

    pred_coll, metrics_coll = db.predictions, db.batch_metrics

    def write_batch(batch_df, batch_id):
        t0 = time.time()
        rows = batch_df.collect()
        if not rows:
            return
        now = datetime.now(timezone.utc)
        now_ms = now.timestamp() * 1000
        docs, latencies = [], []
        for r in rows:
            d = r.asDict()
            d["_id"] = d.pop("flow_uid")                  # replays of the same flow are ignored
            d["correct"] = d["prediction"] == d["true_target"]
            d["sent_at"] = datetime.fromtimestamp(d["sent_at"] / 1000, timezone.utc) if d["sent_at"] else None
            d["kafka_ts"] = datetime.fromtimestamp(d["kafka_ts"] / 1000, timezone.utc) if d["kafka_ts"] else None
            d["processed_at"] = now
            d["batch_id"] = batch_id
            lat = now_ms - d["sent_at"].timestamp() * 1000 if d["sent_at"] else None
            d["latency_ms"] = round(lat, 1) if lat is not None else None
            if lat is not None:
                latencies.append(lat)
            docs.append(d)

        inserted = len(docs)
        try:
            pred_coll.insert_many(docs, ordered=False)
        except BulkWriteError as e:                       # duplicates after a restart: skip them
            dupes = sum(1 for w in e.details.get("writeErrors", []) if w.get("code") == 11000)
            if dupes != len(e.details.get("writeErrors", [])):
                raise
            inserted -= dupes

        latencies.sort()
        pct = lambda p: round(latencies[min(len(latencies) - 1, int(p * len(latencies)))], 1) if latencies else None
        attacks = sum(1 for d in docs if d["prediction"] == 1)
        correct = sum(1 for d in docs if d["correct"])
        metrics_coll.update_one({"batch_id": batch_id}, {"$set": {
            "batch_id": batch_id, "processed_at": now, "rows": len(docs), "inserted": inserted,
            "predicted_attacks": attacks, "predicted_benign": len(docs) - attacks,
            "accuracy": round(correct / len(docs), 5),
            "latency_ms_avg": round(sum(latencies) / len(latencies), 1) if latencies else None,
            "latency_ms_p50": pct(0.50), "latency_ms_p95": pct(0.95), "latency_ms_max": pct(1.0),
            "write_seconds": round(time.time() - t0, 3),
        }}, upsert=True)
        print(f"batch {batch_id:>5}: {len(docs):>5} flows | {attacks:>5} attacks | "
              f"acc {correct / len(docs):.4f} | latency p50 {pct(0.5)} ms, p95 {pct(0.95)} ms")

    query = (out.writeStream
             .foreachBatch(write_batch)
             .option("checkpointLocation", CHECKPOINT)
             .trigger(processingTime=args.trigger)
             .start())

    print(f"Streaming '{args.topic}' -> {args.mongo_uri}/{args.db}.predictions "
          f"(trigger {args.trigger}, up to {args.max_per_batch} msgs/batch). Ctrl+C to stop.")
    try:
        query.awaitTermination()
    except KeyboardInterrupt:
        print("Stopping...")
        query.stop()
    finally:
        spark.stop()
        mongo.close()


if __name__ == "__main__":
    main()
