import re
from pyspark.sql import SparkSession, functions as F

spark = (SparkSession.builder.master("local[4]").appName("IDS-Train")
         .config("spark.driver.memory", "4g").getOrCreate())
spark.sparkContext.setLogLevel("ERROR")

def norm(s):
    return re.sub(r'[^a-z0-9]+', '_', s.strip().lower()).strip('_')

# --- 3a: load ---
files = ["data/raw/Thursday-15-02-2018_TrafficForML_CICFlowMeter.csv",
         "data/raw/Wednesday-21-02-2018_TrafficForML_CICFlowMeter.csv"]
frames = []
for f in files:
    d = spark.read.option("header", True).csv(f)
    frames.append(d.toDF(*[norm(c) for c in d.columns]))

# --- 3b: shared features, cleaning, target, engineered features ---
common = set.intersection(*(set(d.columns) for d in frames))
excluded = {'label', 'timestamp', 'flow_id', 'src_ip', 'dst_ip',
            'source_ip', 'destination_ip', 'src_port', 'source_port'}
# dst_port/protocol are kept as metadata (for the dashboard) but NOT used by the model:
# every attack flow in these two days targets port 80, so they act as a dataset shortcut.
meta = ['dst_port', 'protocol']
features = sorted(common - excluded - set(meta))
print("Model features:", len(features))

raw = frames[0].select('label', *meta, *features)
for d in frames[1:]:
    raw = raw.unionByName(d.select('label', *meta, *features))

raw = raw.filter(F.col('label').isNotNull() & ~F.lower(F.trim('label')).isin('label', ''))

def numeric(k):
    v = F.expr(f'try_cast(`{k}` as double)')
    return F.when(v.isNull() | F.isnan(v) | (F.abs(v) == float('inf')), None).otherwise(v).alias(k)

clean = raw.select(
    'label',
    F.when(F.lower(F.trim('label')) == 'benign', 0).otherwise(1).alias('target'),
    *[numeric(k) for k in meta + features],
)
clean = clean.dropDuplicates(['target', *meta, *features])
clean = clean.withColumn('total_packets', F.col('tot_fwd_pkts') + F.col('tot_bwd_pkts'))
clean = clean.withColumn('log_duration',
                         F.when(F.col('flow_duration') >= 0, F.log1p('flow_duration')))
clean.write.mode('overwrite').parquet('data/clean.parquet')
clean = spark.read.parquet('data/clean.parquet')
print('Clean rows:', clean.count())

# --- 3c: split, train, evaluate, save ---
import json, time
from pyspark.ml import Pipeline
from pyspark.ml.feature import Imputer, VectorAssembler
from pyspark.ml.classification import RandomForestClassifier
from pyspark.ml.evaluation import BinaryClassificationEvaluator, MulticlassClassificationEvaluator

SEED = 42
train, hold = clean.randomSplit([0.8, 0.2], seed=SEED)
train = train.sample(False, 0.25, SEED)   # ~600k training rows keeps it laptop-friendly

model_cols = features + ['total_packets', 'log_duration']
imp_cols = [c + '_imp' for c in model_cols]
pipeline = Pipeline(stages=[
    Imputer(inputCols=model_cols, outputCols=imp_cols, strategy='median'),
    VectorAssembler(inputCols=imp_cols, outputCol='features', handleInvalid='keep'),
    RandomForestClassifier(labelCol='target', featuresCol='features',
                           numTrees=30, maxDepth=10, seed=SEED),
])

print("Training...")
t0 = time.perf_counter()
model = pipeline.fit(train)
print(f"Trained in {time.perf_counter() - t0:.0f}s")

pred = model.transform(hold).cache()
b = BinaryClassificationEvaluator(labelCol='target')
m = MulticlassClassificationEvaluator(labelCol='target', predictionCol='prediction')
metrics = {
    'accuracy': m.evaluate(pred, {m.metricName: 'accuracy'}),
    'precision_attack': m.evaluate(pred, {m.metricName: 'precisionByLabel', m.metricLabel: 1.0}),
    'recall_attack': m.evaluate(pred, {m.metricName: 'recallByLabel', m.metricLabel: 1.0}),
    'f1_attack': m.evaluate(pred, {m.metricName: 'fMeasureByLabel', m.metricLabel: 1.0}),
    'roc_auc': b.evaluate(pred, {b.metricName: 'areaUnderROC'}),
    'pr_auc': b.evaluate(pred, {b.metricName: 'areaUnderPR'}),
}
print(json.dumps(metrics, indent=2))
pred.groupBy('target', 'prediction').count().orderBy('target', 'prediction').show()

# per-label detection rate (recall for attacks, true-negative rate for Benign)
per_label = (pred.groupBy('label')
                 .agg(F.count('*').alias('n'),
                      F.avg((F.col('prediction') == F.col('target')).cast('double')).alias('detection_rate'))
                 .orderBy('label'))
per_label.show(truncate=False)
metrics['per_label'] = {r['label']: {'n': r['n'], 'detection_rate': r['detection_rate']}
                        for r in per_label.collect()}

# save the model + feature list for the streaming job
model.write().overwrite().save('models/rf_pipeline')
json.dump({'features': features, 'meta': meta, 'model_cols': model_cols},
          open('models/features.json', 'w'), indent=2)
json.dump(metrics, open('models/metrics.json', 'w'), indent=2)
print("Model saved to models/rf_pipeline")

# the shuffled 20% holdout becomes the "live traffic" for Kafka
(hold.select('label', *meta, *features)
     .withColumn('flow_uid', F.expr('uuid()'))
     .orderBy(F.rand(SEED)).coalesce(1)
     .write.mode('overwrite').option('header', True).csv('data/stream_source'))
print("Stream source saved to data/stream_source")
