"""
Opt-in tests against real Snowflake and S3. Each is skipped unless its
credentials are set, and each removes only what it created.

    pytest tests/test_live.py -v -rs
"""

from __future__ import annotations
import uuid

import pytest

from src.config import settings
from src.connectors.s3_writer import S3Writer
from src.connectors.snowflake_writer import SnowflakeWriter
from src.monitoring.eval_metrics import evaluate_before_after
from src.monitoring.freshness import run_freshness_check
from src.monitoring.integration import run_integration_checks

pytestmark = pytest.mark.live


@pytest.mark.skipif(not settings.snowflake_configured,
                    reason="Snowflake credentials not set")
def test_snowflake_round_trip(seeded, session, monkeypatch):
    # A throwaway schema keeps test rows out of the evidence tables.
    schema = f"HANDOFF_KIT_TEST_{uuid.uuid4().hex[:8].upper()}"
    monkeypatch.setattr(settings, "SNOWFLAKE_SCHEMA", schema)

    seeded.query_and_log(session, "refund policy", ground_truth_relevant=True)
    cases = [{"query": "refund policy", "ground_truth_relevant": True}]
    freshness = run_freshness_check(session, 30)
    evaluation = evaluate_before_after(seeded, session, cases, 30)
    integration = run_integration_checks(session)

    writer = SnowflakeWriter()
    created = writer.ensure_tables()
    assert created["status"] == "ok", created
    try:
        results = [writer.write_vector_health(freshness),
                   writer.write_eval_metrics(evaluation),
                   writer.write_integration_health(integration)]
        cur = writer._connect().cursor()
        for result in results:
            assert result["status"] == "ok", result
            cur.execute(f"SELECT COUNT(*) FROM {result['table']}")
            assert cur.fetchone()[0] == result["rows"]
    finally:
        writer._connect().cursor().execute(f"DROP SCHEMA IF EXISTS {schema}")
        writer.close()


@pytest.mark.skipif(not settings.s3_configured, reason="S3_BUCKET not set")
def test_s3_round_trip(monkeypatch):
    monkeypatch.setattr(settings, "S3_PREFIX", "handoff-live-test/")
    writer = S3Writer()
    result = writer.write_report({"test": 1}, name="live_test")
    assert result["status"] == "ok", result

    key = result["target"].removeprefix(f"s3://{writer.bucket}/")
    client = writer._get_client()
    try:
        head = client.head_object(Bucket=writer.bucket, Key=key)
        assert head["ContentLength"] == result["bytes"]
    finally:
        client.delete_object(Bucket=writer.bucket, Key=key)
