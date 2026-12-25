"""Unit tests for Cloud.ru S3 verify-before-delete Parquet archiver."""
from __future__ import annotations

import json
from datetime import date
from typing import Any

import pandas as pd
import pytest

from app.highfreq.db_retention_archiver import (
    _is_already_verified_in_s3,
    s3_parquet_key,
    s3_receipt_key,
    upload_and_verify_parquet_to_s3,
)


class _FakeS3:
    def __init__(self, *, corrupt_head_bytes: bool = False) -> None:
        self.objects: dict[tuple[str, str], bytes] = {}
        self.meta: dict[tuple[str, str], dict[str, str]] = {}
        self.corrupt_head_bytes = corrupt_head_bytes

    def put_object(self, *, Bucket: str, Key: str, Body: bytes, **kwargs: Any) -> None:
        self.objects[(Bucket, Key)] = bytes(Body)
        self.meta[(Bucket, Key)] = dict(kwargs.get("Metadata") or {})

    def head_object(self, *, Bucket: str, Key: str) -> dict[str, Any]:
        if (Bucket, Key) not in self.objects:
            raise KeyError(Key)
        ln = len(self.objects[(Bucket, Key)])
        if self.corrupt_head_bytes:
            ln += 13
        return {"ContentLength": ln, "Metadata": self.meta.get((Bucket, Key), {})}

    def get_object(self, *, Bucket: str, Key: str) -> dict[str, Any]:
        if (Bucket, Key) not in self.objects:
            raise KeyError(Key)
        raw = self.objects[(Bucket, Key)]

        class _Body:
            def read(self) -> bytes:
                return raw

        return {"Body": _Body()}

    def delete_object(self, *, Bucket: str, Key: str) -> None:
        self.objects.pop((Bucket, Key), None)


def test_s3_upload_writes_verified_receipt_and_is_idempotent() -> None:
    s3 = _FakeS3()
    df = pd.DataFrame({
        "ts_epoch_sec": [1766000000, 1766000001],
        "symbol": ["BTCUSDT", "BTCUSDT"],
        "ofi": [1.5, -0.4],
        "microprice": [50000.1, 50000.3],
    })
    d = date(2026, 12, 10)
    pkey = s3_parquet_key("postgres_archive", "highfreq_ofi_1s", "BTCUSDT", d)

    assert _is_already_verified_in_s3(s3, "neucast-tokyo-archive", pkey, expected_min_rows=2) is False

    rec = upload_and_verify_parquet_to_s3(
        s3,
        bucket="neucast-tokyo-archive",
        parquet_key=pkey,
        df=df,
        table="highfreq_ofi_1s",
        symbol="BTCUSDT",
        day=d,
    )
    assert rec["rows"] == 2
    assert ("neucast-tokyo-archive", pkey) in s3.objects
    assert ("neucast-tokyo-archive", s3_receipt_key(pkey)) in s3.objects
    assert _is_already_verified_in_s3(s3, "neucast-tokyo-archive", pkey, expected_min_rows=2) is True


def test_s3_head_size_mismatch_aborts_without_receipt_and_cleans_up() -> None:
    s3 = _FakeS3(corrupt_head_bytes=True)
    df = pd.DataFrame({"ts_epoch_sec": [1], "symbol": ["ETHUSDT"], "ofi": [0.1]})
    d = date(2026, 12, 10)
    pkey = s3_parquet_key("postgres_archive", "highfreq_ofi_1s", "ETHUSDT", d)

    with pytest.raises(RuntimeError, match="S3 HEAD verification failed"):
        upload_and_verify_parquet_to_s3(
            s3,
            bucket="neucast-tokyo-archive",
            parquet_key=pkey,
            df=df,
            table="highfreq_ofi_1s",
            symbol="ETHUSDT",
            day=d,
        )

    # Neither the corrupt object nor any .verified.json receipt may remain!
    assert ("neucast-tokyo-archive", pkey) not in s3.objects
    assert ("neucast-tokyo-archive", s3_receipt_key(pkey)) not in s3.objects
    _ = json
