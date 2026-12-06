import json
import sys
import time
from pathlib import Path

import httpx
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))
from attrition.data import clean, load_raw
from attrition_risk.config import FEATURE_COLUMNS

BASE_URL = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8000"
CLIENT_CHUNKS = [None, 1_000, 5_000, 10_000]  # rows per HTTP request (None = one request)
SERVER_CHUNKS = [None, 500, 1_000, 5_000]  # chunk_size sent to the API (None = omitted)
N_SINGLE_CALLS = 30
N_LOOP_ROWS = 200
SCALING_SIZES = [1_000, 5_000, 10_000, 25_000, 50_000]
PEAK_HEADER = "X-Attrition-Peak-Python-Bytes"
OUT, FIG = ROOT / "reports", ROOT / "reports" / "figures"

df = clean(load_raw())
workforce = df[FEATURE_COLUMNS]
large = workforce.sample(n=50_000, replace=True, random_state=42).reset_index(
    drop=True
)  # stress test only


def to_records(frame):
    return json.loads(frame.to_json(orient="records"))


records = {"workforce": to_records(workforce), "large": to_records(large)}
client = httpx.Client(base_url=BASE_URL, timeout=600.0)
assert client.get("/health").status_code == 200
info = client.get("/model-info").json()
print(f"Service: {BASE_URL}, version {info['service_version']}, threshold {info['threshold']}")
print(
    f"Request size: workforce {len(json.dumps({'employees': records['workforce']})) / 1e6:.2f} MB"
)
print(f"Request size: large {len(json.dumps({'employees': records['large']})) / 1e6:.1f} MB")

# 1. single /predict latency
sample = records["workforce"][0]
client.post("/predict", json=sample)  # warm-up call
lat = []
for _ in range(N_SINGLE_CALLS):
    t0 = time.perf_counter()
    client.post("/predict", json=sample).raise_for_status()
    lat.append((time.perf_counter() - t0) * 1000)
lat = np.array(lat)
# naive loop: score N rows one request at a time, then extrapolate
t0 = time.perf_counter()
loop_preds = [client.post("/predict", json=r).json() for r in records["workforce"][:N_LOOP_ROWS]]
loop_s = time.perf_counter() - t0
per_row = loop_s / N_LOOP_ROWS
latency = pd.DataFrame(
    [
        ("single /predict calls timed", N_SINGLE_CALLS),
        ("median latency ms", round(float(np.median(lat)), 1)),
        ("p95 latency ms", round(float(np.percentile(lat, 95)), 1)),
        ("max latency ms", round(float(lat.max()), 1)),
        ("loop of single requests: employees", N_LOOP_ROWS),
        ("loop of single requests: total s", round(loop_s, 2)),
        ("loop of single requests: ms per employee", round(per_row * 1000, 1)),
        ("loop extrapolated to the workforce: s", round(per_row * len(workforce), 1)),
        ("loop extrapolated to 50,000: min", round(per_row * 50_000 / 60, 1)),
    ],
    columns=["measure", "value"],
)
latency.to_csv(OUT / "scaling_latency.csv", index=False)
print(latency)


# 2. /predict-batch strategies
def post_batch(rows, server_chunk=None):
    body = {"employees": rows}
    if server_chunk is not None:
        body["chunk_size"] = int(server_chunk)
    resp = client.post("/predict-batch", json=body)
    resp.raise_for_status()
    return resp.json(), int(resp.headers[PEAK_HEADER])


def run_strategy(rows, client_chunk=None, server_chunk=None):
    slices = (
        [rows]
        if client_chunk is None
        else [rows[i : i + client_chunk] for i in range(0, len(rows), client_chunk)]
    )
    t0 = time.perf_counter()
    preds, peaks = [], []
    for s in slices:
        p, peak = post_batch(s, server_chunk)
        preds.extend(p)
        peaks.append(peak)
    return time.perf_counter() - t0, max(peaks), len(slices), preds


results, reference = [], {}
for name, rows in records.items():
    for cc in CLIENT_CHUNKS:
        if cc is not None and cc >= len(rows):
            continue
        for sc in SERVER_CHUNKS:
            if sc is not None and sc >= (cc or len(rows)):
                continue
            wall, peak, n_req, preds = run_strategy(rows, cc, sc)
            scores = np.array([p["risk_score"] for p in preds])
            reference.setdefault(name, scores)
            results.append(
                {
                    "workload": name,
                    "rows": len(rows),
                    "client_chunk": cc or "none",
                    "server_chunk": sc or "none",
                    "requests": n_req,
                    "wall_s": round(wall, 2),
                    "rows_per_s": round(len(rows) / wall),
                    "peak_server_MB": round(peak / 1e6, 1),
                    "same_scores_as_first": bool(np.allclose(scores, reference[name])),
                }
            )
res = pd.DataFrame(results)

# Consistency: batch scores equal single-request scores for the looped rows
batch_first = reference["workforce"][:N_LOOP_ROWS]
loop_scores = np.array([p["risk_score"] for p in loop_preds])
res.to_csv(OUT / "scaling_results.csv", index=False)
print(res)
print("All strategies give identical scores:", bool(res.same_scores_as_first.all()))
print(
    f"Batch scores equal one-at-a-time scores for the first {N_LOOP_ROWS} employees:",
    bool(np.allclose(batch_first, loop_scores)),
)

# 3. scaling with rows per request
scale = []
for n in SCALING_SIZES:
    rows = records["large"][:n]
    t0 = time.perf_counter()
    _, peak = post_batch(rows)
    scale.append({"rows": n, "wall_s": time.perf_counter() - t0, "peak_server_MB": peak / 1e6})
scale = pd.DataFrame(scale)
scale.round(2).to_csv(OUT / "scaling_by_size.csv", index=False)
print(scale.round(2))

# Figure
fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
axes[0].plot(scale.rows, scale.wall_s, marker="o")
axes[0].set(
    xlabel="Employees in one /predict-batch request",
    ylabel="Wall time (s)",
    title="Time grows with batch size",
)
axes[1].plot(scale.rows, scale.peak_server_MB, marker="o", color="#c0504d")
axes[1].set(
    xlabel="Employees in one /predict-batch request",
    ylabel="Peak Python memory on server (MB)",
    title="Memory grows with batch size",
)
for ax in axes:
    ax.axvline(len(workforce), color="grey", ls=":", lw=1)
    ax.text(
        len(workforce),
        ax.get_ylim()[1] * 0.92,
        " whole workforce\n (1,470)",
        fontsize=8,
        color="grey",
    )
fig.suptitle("/predict-batch scaling (50k rows are synthetic, for stress testing only)")
fig.tight_layout()
fig.savefig(FIG / "fig16_scaling_by_size.png", dpi=200)
plt.close(fig)
