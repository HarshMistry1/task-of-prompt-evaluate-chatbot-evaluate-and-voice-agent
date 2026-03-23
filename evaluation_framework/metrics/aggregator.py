import numpy as np


def normalize_metric(name, value):
    """
    Normalize all metrics to 0–1 scale
    """

    # Already binary or ratio
    if name in ["personalization", "cta", "opt_out", "brevity", "interrupt"]:
        return float(value)

    # Spam score (lower is better)
    if name == "spam":
        return 1 - value

    # LLM scores (1–5 → 0–1)
    if name in ["reply_intent", "objection", "engagement", "flow", "hallucination"]:
        return (value - 1) / 4

    return float(value)


def aggregate_raw(results):
    """
    Combine all raw metric values
    """
    metrics = {}

    for r in results:
        for k, v in r["metrics"].items():
            metrics.setdefault(k, []).append(v)

    return metrics


def aggregate_normalized(results):
    raw = aggregate_raw(results)
    normalized = {}

    for metric, values in raw.items():
        norm_vals = [normalize_metric(metric, v) for v in values]
        normalized[metric] = float(np.mean(norm_vals))

    return normalized


def channel_scores(results):
    channels = {}

    for r in results:
        ch = r.get("channel", "unknown")
        channels.setdefault(ch, []).append(r)

    scores = {}

    for ch, items in channels.items():
        scores[ch] = aggregate_normalized(items)

    return scores


def overall_score(normalized_metrics):
    """
    Weighted scoring based on importance
    """

    weights = {
        "reply_intent": 0.2,
        "objection": 0.2,
        "flow": 0.2,
        "engagement": 0.1,
        "cta": 0.1,
        "personalization": 0.1,
        "brevity": 0.05,
        "interrupt": 0.05
    }

    score = 0
    total_weight = 0

    for k, w in weights.items():
        if k in normalized_metrics:
            score += normalized_metrics[k] * w
            total_weight += w

    return score / total_weight if total_weight else 0



# Full Aggregation Pipeline
def aggregate_all(results):
    """
    Main function to call
    """

    # Add channel info if missing
    for r in results:
        if "channel" not in r:
            r["channel"] = "unknown"

    normalized = aggregate_normalized(results)
    channel_level = channel_scores(results)
    overall = overall_score(normalized)

    return {
        "normalized_metrics": normalized,
        "channel_scores": channel_level,
        "overall_score": overall
    }