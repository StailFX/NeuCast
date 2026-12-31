"""Regression tests for Celery result `_df_json` validation in `app.main._render_success_result`.

Verifies that `_render_success_result`:
1. Rejects missing `_df_json` with `KeyError` before sentiment lookup or DB writes.
2. Rejects malformed `_df_json` with `ValueError` before sentiment lookup or DB writes.
3. Accepts valid `_df_json`, strips it from the payload, persists Ticker/ModelInfo, and returns HTTP 200.
"""
from __future__ import annotations

import asyncio
import importlib
import os
import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import MagicMock

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from starlette.requests import Request


def _load_main_module():
    """Import `app.main` without loading heavy ML stacks or leaking stubs."""
    os.environ.setdefault("DATABASE_URL", "sqlite:///:memory:")
    if "app.main" in sys.modules:
        return sys.modules["app.main"]

    installed_stubs: list[tuple[str, str, ModuleType]] = []

    if "app.prediction" not in sys.modules:
        pred_stub = ModuleType("app.prediction")
        pred_stub.run_prediction = lambda *args, **kwargs: None
        pred_stub.fetch_and_preprocess = lambda *args, **kwargs: None
        pred_stub.apply_sentiment_bias = lambda *args, **kwargs: None
        pred_stub.SEQ_LEN = 1
        pred_stub.MODEL_COLS = []
        sys.modules["app.prediction"] = pred_stub
        installed_stubs.append(("app.prediction", "prediction", pred_stub))

    if "app.sentiment" not in sys.modules:
        sent_stub = ModuleType("app.sentiment")
        sent_stub.analyze_sentiment = lambda *args, **kwargs: None
        sys.modules["app.sentiment"] = sent_stub
        installed_stubs.append(("app.sentiment", "sentiment", sent_stub))

    if "app.portfolio" not in sys.modules:
        port_stub = ModuleType("app.portfolio")
        port_stub.optimize_portfolio = lambda *args, **kwargs: None
        sys.modules["app.portfolio"] = port_stub
        installed_stubs.append(("app.portfolio", "portfolio", port_stub))

    try:
        return importlib.import_module("app.main")
    finally:
        app_pkg = sys.modules.get("app")
        for mod_name, attr_name, stub in installed_stubs:
            if sys.modules.get(mod_name) is stub:
                sys.modules.pop(mod_name, None)
            if app_pkg is not None and getattr(app_pkg, attr_name, None) is stub:
                delattr(app_pkg, attr_name)


def _make_request() -> Request:
    return Request({
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": "GET",
        "scheme": "http",
        "path": "/predict/result/test-task",
        "raw_path": b"/predict/result/test-task",
        "query_string": b"",
        "headers": [],
        "client": ("127.0.0.1", 12345),
        "server": ("testserver", 80),
    })


def _make_result_payload(ticker: str, df_json: str | None = '{"close":{"0":1}}') -> dict:
    payload = {
        "ticker": ticker,
        "start_date": "2025-01-01",
        "end_date": "2025-02-01",
        "days_ahead": 1,
        "model_name": "Ensemble (TCN+CatBoost)",
        "mae": 1.25,
        "rmse": 1.75,
        "mape": 0.85,
        "r2": 0.92,
        "dir_acc": 55.0,
        "train_size": 1,
        "dates": ["2025-01-30", "2025-01-31"],
        "y_act": [100.0, 101.0],
        "y_pred": [100.5, 101.2],
        "future_dates": ["2025-02-03"],
        "future_preds": [102.0],
        "future_upper": [103.0],
        "future_lower": [101.0],
        "future_p5": [100.0],
        "future_p95": [104.0],
        "rsi": [50.0, 52.0],
        "macd": [0.1, 0.2],
        "signal": [0.05, 0.1],
        "bb_upper": [105.0, 106.0],
        "bb_lower": [95.0, 96.0],
        "atr": [1.0, 1.1],
        "model_comparison": {},
        "model_metrics": {},
        "feature_importance": {},
        "residuals": [0.5, 0.2],
        "corr_data": [[1.0]],
        "corr_labels": ["Close"],
    }
    if df_json is not None:
        payload["_df_json"] = df_json
    return payload


@pytest.fixture
def isolated_db():
    app_main = _load_main_module()
    engine = create_engine("sqlite:///:memory:")
    app_main.Base.metadata.create_all(bind=engine)
    session_factory = sessionmaker(bind=engine)
    session = session_factory()
    try:
        yield app_main, session
    finally:
        session.close()
        engine.dispose()


def test_render_success_result_missing_df_json_raises_before_side_effects(
    isolated_db, monkeypatch
):
    app_main, db = isolated_db
    sentiment_mock = MagicMock(side_effect=RuntimeError("offline"))
    monkeypatch.setattr(app_main, "analyze_sentiment", sentiment_mock)

    async_result = SimpleNamespace(
        result=_make_result_payload("TEST-MISSING", df_json=None)
    )

    with pytest.raises(KeyError, match="_df_json"):
        asyncio.run(
            app_main._render_success_result(
                async_result, _make_request(), db, None, "user"
            )
        )

    assert sentiment_mock.call_count == 0
    assert db.query(app_main.Ticker).count() == 0
    assert db.query(app_main.ModelInfo).count() == 0


def test_render_success_result_malformed_df_json_raises_before_side_effects(
    isolated_db, monkeypatch
):
    app_main, db = isolated_db
    sentiment_mock = MagicMock(side_effect=RuntimeError("offline"))
    monkeypatch.setattr(app_main, "analyze_sentiment", sentiment_mock)

    async_result = SimpleNamespace(
        result=_make_result_payload("TEST-MALFORMED", df_json="{broken")
    )

    with pytest.raises(ValueError):
        asyncio.run(
            app_main._render_success_result(
                async_result, _make_request(), db, None, "user"
            )
        )

    assert sentiment_mock.call_count == 0
    assert db.query(app_main.Ticker).count() == 0
    assert db.query(app_main.ModelInfo).count() == 0


def test_render_success_result_valid_df_json_renders_200_and_persists(
    isolated_db, monkeypatch
):
    app_main, db = isolated_db
    sentiment_mock = MagicMock(side_effect=RuntimeError("offline"))
    monkeypatch.setattr(app_main, "analyze_sentiment", sentiment_mock)

    payload = _make_result_payload("TEST-VALID", df_json='{"close":{"0":1}}')
    async_result = SimpleNamespace(result=payload)

    response = asyncio.run(
        app_main._render_success_result(
            async_result, _make_request(), db, None, "user"
        )
    )

    assert response.status_code == 200
    assert "_df_json" not in payload
    assert sentiment_mock.call_count == 1
    assert db.query(app_main.Ticker).filter_by(symbol="TEST-VALID").count() == 1
    assert db.query(app_main.ModelInfo).count() == 1
