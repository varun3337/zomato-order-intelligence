"""Per-process request metrics with a small, explicit log schema."""
import json
from collections import deque
from datetime import datetime, timezone
from pathlib import Path
from threading import Lock

import numpy as np

LOG = Path("logs/predictions.jsonl")
ETA, CANCEL, ASK = "/predict/eta", "/predict/cancel-risk", "/support/ask"
ENDPOINTS = (ETA, CANCEL, ASK)
SCHEMA = {"timestamp", "endpoint", "model_version", "prediction", "confidence", "latency_ms", "status"}


class Monitor:
    def __init__(self):
        self.lock = Lock()
        self.predictions = self.errors = 0
        self.recent = deque(maxlen=100)
        self.latencies = deque(maxlen=10000)
        LOG.parent.mkdir(exist_ok=True)

    def record(self, endpoint, version, prediction, confidence, ms, status):
        assert endpoint in ENDPOINTS
        assert prediction in (None, "answered", "refused") or type(prediction) in (int, float)
        entry = {"timestamp": datetime.now(timezone.utc).isoformat(), "endpoint": endpoint,
                 "model_version": version, "prediction": prediction, "confidence": confidence,
                 "latency_ms": round(ms, 6), "status": status}
        with self.lock:
            with LOG.open("a", encoding="utf-8") as log:
                log.write(json.dumps(entry, allow_nan=False) + "\n")
            self.predictions += 1
            self.errors += int(status >= 400)
            if endpoint == CANCEL and status == 200:
                self.recent.append(int(prediction))
            self.latencies.append(entry["latency_ms"])

    def summary(self):
        with self.lock:
            values = np.percentile(self.latencies, [50, 95, 99]) if self.latencies else [0] * 3
            return {"requests": self.predictions, "errors": self.errors,
                    "window": len(self.recent), "flag_share": float(np.mean(self.recent)) if self.recent else 0,
                    **{key: float(v) for key, v in zip(("p50", "p95", "p99"), values)}}
