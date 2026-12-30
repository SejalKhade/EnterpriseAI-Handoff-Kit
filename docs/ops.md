# Operations

## Status

API deployed on Render's free tier: https://handoff-kit-api.onrender.com

Checks started on 2026-12-30. The first one passed. That is too little data to
report a success rate or response times.

## What is measured

`.github/workflows/health-check.yml` is scheduled hourly. Each run calls
`/api/status` and `/api/evaluate` and appends one line to `history.jsonl` on the
`health-history` branch. To summarise it:

    git fetch origin health-history
    git show origin/health-history:history.jsonl > history.jsonl
    python scripts/probe.py summary history.jsonl

Read the numbers with these limits in mind:

- The success rate covers only the checks that ran. It is not continuous uptime,
  and GitHub can delay or drop scheduled runs.
- A free host sleeps when idle, so `status_s` mostly measures cold starts.
- The evaluation uses the bundled demo corpus, reseeded on each restart. It shows
  that the service works, not how it performs on real traffic.

## Incidents

Only incidents that happened on the deployment. None recorded so far.

For each one:

- **Date and duration**
- **What broke, and how it was noticed**
- **Cause**
- **Fix**
- **What now prevents or detects it**
