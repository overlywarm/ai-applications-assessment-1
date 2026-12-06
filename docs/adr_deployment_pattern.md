# ADR 001: Score the workforce in a monthly batch

## Status

Accepted.

## Context

HR reviews flags once a month, so nothing needs an instant answer. The workforce is 1,470 employees. A made-up batch of 50,000 was used as a stress test.

Measured on one container on a laptop (`reports/scaling_results.csv`, `reports/scaling_latency.csv`):

| Strategy | Employees | Requests | Time | Peak memory |
| --- | --- | --- | --- | --- |
| One `/predict` call each | 200 | 200 | 5.8 ms each | not measured |
| One `/predict-batch` request | 1,470 | 1 | 0.24 s | 2.5 MB |
| One `/predict-batch` request | 50,000 | 1 | 5.9 s | 82.7 MB |
| Client chunks of 5,000 | 50,000 | 10 | 5.1 s | 8.3 MB |
| Client chunks of 1,000 | 50,000 | 50 | 5.8 s | 1.7 MB |
| Server `chunk_size` 500 | 50,000 | 1 | 8.2 s | 12.3 MB |

All strategies gave the same scores.

## Decision

Batch scoring. Once a month a scheduled job sends the whole workforce to `/predict-batch` in one request. `/predict` stays for re-scoring one employee after a record is corrected. One container is enough. A much bigger workforce would be sent in chunks of 5,000.

A live API that scores people as their records change was rejected, because nothing needs a real-time answer and HR would have no fixed point to review the flags.

## Consequences

- Easier: one list a month, one small container, and the drift check runs on the same batch.
- Harder: a change mid-month is not picked up until the next run, and a failed run has to be noticed.
- Reconsider if HR needs same-day alerts or one container can no longer cope.
