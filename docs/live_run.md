# Live connector run, 2026-12-29

| Connector | Result |
|---|---|
| Snowflake | Ran live. Rows written and counted back. |
| S3 | Ran live on the third run. Object written and listed. |

## Snowflake

Target: `ENTERPRISE_AI_OPS.HANDOFF_KIT`, on a trial account. Authentication used a
programmatic access token (one-day expiry) passed as `SNOWFLAKE_PASSWORD`, with a
network policy limited to one IP address.

Three evaluations were run through `POST /api/evaluate` with `{"write_external": true}`.
The API reported `status: ok` for all three writes each time. Counts are from
`SELECT COUNT(*)` on each table.

| Table | Before | Run 1 (19:12:36 UTC) | Run 2 (19:14:09 UTC) | Run 3 (20:02:23 UTC) |
|---|---|---|---|---|
| `VECTOR_DB_HEALTH` | no table | 10 | 20 | 30 |
| `EVAL_METRICS_HISTORY` | no table | 2 | 4 | 6 |
| `INTEGRATION_HEALTH` | no table | 1 | 2 | 3 |

![Snowflake row counts after run 3](snowflake_counts.png)

Run 1 used demo data seeded months earlier, so all 10 documents scored Critical and
recall with freshness ranking was 0. Its rows are still in the tables. Before run 2
the demo corpus was reseeded (`python scripts/seed_corpus.py --reset`).

Run 2 and run 3 gave the same results:

| Metric | Without freshness ranking | With freshness ranking |
|---|---|---|
| Precision | 0.6154 | 0.8889 |
| Recall | 1.0 | 1.0 |
| False positive rate | 0.5 | 0.1 |

Freshness: 2 fresh, 4 stale, 4 critical, 2 with content drift.

These figures come from the bundled demo corpus and its labelled test set, not from
customer data.

## S3

Bucket `sejal-handoff-kit-test` in `us-east-2`. Runs 1 and 2 were made with
`S3_BUCKET` unset and reported `status: fallback`. Run 3 reported `status: ok`,
22048 bytes.

Object key:

```
health-reports/2026/12/29/health_report_20261229T200228Z.json
```

Output of `aws s3 ls s3://sejal-handoff-kit-test/ --recursive`:

```
2026-12-29 14:02:30      22048 health-reports/2026/12/29/health_report_20261229T200228Z.json
```

![The report object in the S3 console](s3_report.png)

The live S3 test wrote one object under `handoff-live-test/`, checked its size and
deleted it.

## Commands

Settings came from environment variables, loaded from the git-ignored `.env` by a
small wrapper (the application itself does not read `.env`).

```
pip install -r requirements.txt snowflake-connector-python boto3
pytest tests/test_live.py -v -rs                   # 2 passed
uvicorn src.api.main:app --port 8765
POST http://127.0.0.1:8765/api/evaluate  {"write_external": true}
SELECT COUNT(*) FROM ENTERPRISE_AI_OPS.HANDOFF_KIT.<table>;
aws s3 ls s3://sejal-handoff-kit-test/ --recursive
```

The live Snowflake test writes to a throwaway schema and drops it afterwards.

## Errors met along the way

| Error | Cause and fix |
|---|---|
| `User '<USERNAME>' does not exist or not authorized` | The username is stored in lowercase. Quote it in SQL. |
| `Programmatic access token is invalid` | The connector was given the username. With Google sign-in the `LOGIN_NAME` differs; use that (`DESC USER`). |
| `s3:CreateBucket` explicit deny in a service control policy, on two AWS accounts, `us-east-1` | Creating the bucket in `us-east-2` through the console worked. A region restriction is the likely cause, not confirmed. |

## Time

Started 11:24 local time, against a 90-minute limit. The last run finished at about 14:02,
so the limit was exceeded, mostly on account sign-in, token and AWS setup. Package install into the new venv took about 11
minutes.
