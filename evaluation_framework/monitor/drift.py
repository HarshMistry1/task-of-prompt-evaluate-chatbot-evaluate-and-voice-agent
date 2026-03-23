TIER_1 = ["reply_intent", "objection", "flow"]
TIER_2 = ["cta", "engagement", "brevity", "personalization"]



def detect_drift(current, baseline):
    alerts = []

    # Tier 1: critical
    for metric in TIER_1:
        if metric in current and metric in baseline:
            if current[metric] < 0.8 * baseline[metric]:
                alerts.append({
                    "metric": metric,
                    "severity": "HIGH",
                    "current": current[metric],
                    "baseline": baseline[metric]
                })

    # Tier 2: another (need 2+ drops)
    drops = 0
    for metric in TIER_2:
        if metric in current and metric in baseline:
            if current[metric] < 0.85 * baseline[metric]:
                drops += 1

    if drops >= 2:
        alerts.append({
            "metric": "multiple_secondary",
            "severity": "MEDIUM",
            "count": drops
        })

    return alerts