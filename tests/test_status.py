import os

import pandas as pd
import pytest

from fivers_bot import cbank, data as dm, gold, macro, market


def test_macro_falls_back_to_primary_sources(tmp_path, monkeypatch):
    """FRED унасан үед ижил тоог Сангийн яам/CBOE-оос авна, дутуу цувралыг нуухгүй."""
    from fivers_bot import crossasset as ca, usmacro as um
    idx = pd.date_range("2026-12-01", periods=3, tz="UTC")
    monkeypatch.setattr(um, "treasury", lambda root: pd.DataFrame({"y2": [4.0, 4.1, 4.2], "y10": [4.5, 4.6, 4.8]}, index=idx))
    monkeypatch.setattr(ca, "real_yield", lambda root: pd.Series([2.0, 2.1, 2.2], index=idx))
    monkeypatch.setattr(um, "vix", lambda root: None)
    df, meta = macro.macro_series(str(tmp_path))
    assert df["DGS10"].iloc[-1] == 4.8 and df["T10Y2Y"].iloc[-1] == pytest.approx(0.6)
    assert meta["missing"] == ["VIXCLS", "ECB_Y2"]
    df, meta = macro.macro_series(str(tmp_path))                 # кэшээс уншихад ч дутууг мэдээлнэ
    assert meta["cached"] and meta["missing"] == ["VIXCLS", "ECB_Y2"]


def test_partial_macro_is_retried_sooner(tmp_path, monkeypatch):
    os.makedirs(tmp_path / "cache")
    p = tmp_path / "cache" / macro.MACRO_FILE
    pd.DataFrame({"ECB_Y2": [2.0]}, index=pd.DatetimeIndex(["2026-12-01"], tz="UTC")).to_parquet(p)
    import time
    os.utime(p, (time.time() - 2 * 3600,) * 2)                   # 2 цагийн өмнөх, дутуу кэш
    calls = []
    monkeypatch.setattr(macro, "_primary", lambda root, miss: calls.append(miss) or {})
    macro.macro_series(str(tmp_path))
    assert calls


def test_sources_do_not_claim_failed_feed_is_ok(tmp_path, monkeypatch):
    import json
    os.makedirs(tmp_path / "cache")
    os.makedirs(tmp_path / "views")
    (tmp_path / "views" / "bank_views.json").write_text('{"views": []}', encoding="utf-8")
    st = {"FXStreet": {"ok": False, "n": 0, "msg": "403 Client Error"}, cbank.YAHOO: {"ok": True, "n": 9, "last_ok": "2026-12-25T03:00:00Z"},
          "Fed Илтгэл": {"ok": True, "n": 3, "last_ok": "2026-12-25T03:00:00Z"}}
    (tmp_path / "cache" / "cbank_feeds.json").write_text(json.dumps({"status": st}), encoding="utf-8")
    monkeypatch.setattr(dm, "mt5_status", lambda: {"connected": False, "reason": "тест"})
    rows = {r["name"]: r for r in market.sources(str(tmp_path))}
    assert rows["FXStreet RSS"]["ok"] is False and "403" in rows["FXStreet RSS"]["detail"]
    assert rows["Yahoo Finance мэдээ"]["ok"] is True
    assert rows["CFTC COT"]["ok"] is False
    assert not any(k.startswith("_") for r in rows.values() for k in r)


def test_holiday_is_not_reported_as_failure(monkeypatch):
    monkeypatch.setattr(dm, "_mt5_config", lambda: None)
    monkeypatch.setitem(dm._MT5, "source", "yahoo")
    now, last = pd.Timestamp("2026-12-24 23:45", tz="UTC"), pd.Timestamp("2026-12-23 16:30", tz="UTC")
    assert "баярын" in dm.market_closed("DAX40", "index", now, last=last, limit=30)
    old = pd.Timestamp("2026-12-22 16:30", tz="UTC")
    assert dm.market_closed("NAS100", "index", now, last=old, limit=30) is None         # АНУ 12/23-нд нээлттэй: жинхэнэ хоцролт
    fx = dm.market_closed("EURUSD", "forex", pd.Timestamp("2026-12-25 12:00", tz="UTC"), last=pd.Timestamp("2026-12-24 21:00", tz="UTC"), limit=6)
    assert "баярын" in fx
    assert dm.market_closed("EURUSD", "forex", pd.Timestamp("2026-12-23 12:00", tz="UTC"),
                            last=pd.Timestamp("2026-12-22 21:00", tz="UTC"), limit=6) is None
    # 12/24-нд АНУ-ын фючерс, металл эрт (18:00 UTC орчим) хаагддаг
    assert "баярын" in dm.market_closed("XAUUSD", "metal", pd.Timestamp("2026-12-25 03:03", tz="UTC"),
                                        last=pd.Timestamp("2026-12-24 18:00", tz="UTC"), limit=6)
    assert dm.market_closed("BTCUSD", "crypto", pd.Timestamp("2026-12-25 12:00", tz="UTC"),
                            last=pd.Timestamp("2026-12-24 21:00", tz="UTC"), limit=3) is None


def test_substitute_holiday():
    import datetime as dt
    assert dt.date(2026, 12, 28) in dm.holidays("UK100", "index", 2026)       # 12/26 нь Бямба
    assert dt.date(2026, 4, 3) in dm.holidays("XAUUSD", "metal", 2026)        # Их баасан
    assert dt.date(2026, 4, 3) not in dm.holidays("EURUSD", "forex", 2026)


def test_gold_targets_use_latest_view_per_bank():
    today = pd.Timestamp.now(tz="UTC").date()
    base = {"instrument": "XAUUSD", "bank": "X Bank", "direction": "BUY", "url": "https://x.com/a", "source": "X"}
    views = [{**base, "target": 4000.0, "published": str(today - pd.Timedelta(days=20))},
             {**base, "target": 4400.0, "published": str(today - pd.Timedelta(days=2))}]
    out = gold.bank_targets(views, 4200.0, today)
    assert [r["target"] for r in out["targets"]] == [4400.0] and out["targets"][0]["verified"] is True
