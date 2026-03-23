import json
from pipelines.evaluation_pipeline import *
from metrics.aggregator import aggregate_all

with open("dataset/synthetic_data.json") as f:
    dataset = json.load(f)

results = []

for item in dataset:
    if item["channel"] == "email":
        results.append(run_email_eval(item["input"]))
    elif item["channel"] == "whatsapp":
        results.append(run_whatsapp_eval(item["input"]))
    elif item["channel"] == "voice":
        results.append(run_voice_eval(item["input"]))

metrics = aggregate_all(results)

print("Final Metrics:", metrics)