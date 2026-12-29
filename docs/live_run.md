# Live connector run, 2026-12-29

| Connector | Result |
|---|---|
| Snowflake | Ran live. Rows written and counted back. |
| S3 | **Not run live.** Reports went to the local fallback. |

## Snowflake

Target: `ENTERPRISE_AI_OPS.HANDOFF_KIT`, on a trial account. Authentication used a
programmatic access token (one-day expiry) passed as `SNOWFLAKE_PASSWORD`, with a
network policy limited to one IP address.

Two evaluations were run through `POST /api/evaluate` with `{"write_external": true}`.
The API reported `status: ok` for all three writes both times. Counts are from
`SELECT COUNT(*)` on each table.

| Table | Before | After run 1 (19:12:36 UTC) | After run 2 (19:14:09 UTC) |
|---|---|---|---|
| `VECTOR_DB_HEALTH` | no table | 10 | 20 |
| `EVAL_METRICS_HISTORY` | no table | 2 | 4 |
| `INTEGRATION_HEALTH` | no table | 1 | 2 |

Run 1 used demo data seeded months earlier, so all 10 documents scored Critical and
recall with freshness ranking was 0. Its rows are still in the tables. Before run 2
the demo corpus was reseeded (`python scripts/seed_corpus.py --reset`).

Run 2 results:

| Metric | Without freshness ranking | With freshness ranking |
|---|---|---|
| Precision | 0.6154 | 0.8889 |
| Recall | 1.0 | 1.0 |
| False positive rate | 0.5 | 0.1 |

Freshness: 2 fresh, 4 stale, 4 critical, 2 with content drift.

These figures come from the bundled demo corpus and its labelled test set, not from
customer data.

## S3

No object was written, so there are no object keys or `aws s3 ls` output to record.
Creating the bucket `sejal-handoff-kit-test` failed:

```
AccessDenied ... s3:CreateBucket ... with an explicit deny in a service control policy
```

The AWS user configured on this machine belongs to an organization whose policy
blocks bucket creation. The evaluation runs were made with `S3_BUCKET` unset, and
the API reported `status: fallback`, `reason: S3_BUCKET not configured`.

## Commands

Settings came from environment variables, loaded from the git-ignored `.env` by a
small wrapper (the application itself does not read `.env`).

```
pip install -r requirements.txt snowflake-connector-python boto3
pytest tests/test_live.py -v -rs -k snowflake      # 1 passed
uvicorn src.api.main:app --port 8765
POST http://127.0.0.1:8765/api/evaluate  {"write_external": true}
SELECT COUNT(*) FROM ENTERPRISE_AI_OPS.HANDOFF_KIT.<table>;
```

The live Snowflake test writes to a throwaway schema and drops it afterwards.

## Errors met along the way

| Error | Cause and fix |
|---|---|
| `User '<USERNAME>' does not exist or not authorized` | The username is stored in lowercase. Quote it in SQL. |
| `Programmatic access token is invalid` | The connector was given the username. With Google sign-in the `LOGIN_NAME` differs; use that (`DESC USER`). |
| `s3:CreateBucket` explicit deny | Organization policy. Not resolved. |

## Time

Started 11:24 local time, against a 90-minute limit. The limit was exceeded, mostly on
account sign-in and token setup. Package install into the new venv took about 11
minutes.
