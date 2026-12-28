"""1-р сарын эхээр шинэ оны файл хараахан байхгүй (404) үед өгөгдөл хөлдөхгүй байх ёстой."""
import datetime as dt
import os

import pandas as pd
import pytest

from fivers_bot import cot, crossasset as ca, usmacro as um


def _cot(dates):
    return pd.DataFrame({"date": pd.to_datetime(dates), "code": "099741", "name": "EURO FX", "oi": 1.0,
                         "spec_net": 1.0, "inst_net": 1.0})


@pytest.fixture
def cot_dir(tmp_path, monkeypatch):
    class Jan(dt.datetime):
        @classmethod
        def now(cls, tz=None):
            return cls(2027, 1, 4, 12, tzinfo=tz)
    monkeypatch.setattr(cot, "datetime", Jan)
    monkeypatch.setattr(cot, "normalize", lambda year, rep: _cot([f"{year}-12-15", f"{year}-12-29"]))
    for rep in cot.URLS:
        p = tmp_path / f"cot_norm_{rep}.parquet"
        _cot(["2026-12-15"]).to_parquet(p)
        os.utime(p, (1, 1))
    return tmp_path


def test_cot_keeps_december_when_new_year_missing(cot_dir, monkeypatch):
    def dl(rep, year):
        if year == 2027:
            raise cot.CotError("404")
        return year
    monkeypatch.setattr(cot, "_download", dl)
    assert cot.load(str(cot_dir))["fin"].date.max() == pd.Timestamp("2026-12-29")


def test_cot_total_failure_keeps_old(cot_dir, monkeypatch):
    def dl(rep, year):
        raise cot.CotError("сүлжээ алга")
    monkeypatch.setattr(cot, "_download", dl)
    assert cot.load(str(cot_dir))["fin"].date.max() == pd.Timestamp("2026-12-15")


@pytest.mark.parametrize("mod,fname,col,fn", [
    (um, "us_treasury.parquet", {"y2": [4.0], "y10": [4.5]}, "treasury"),
    (ca, "us_real_yield.parquet", {"ry10": [2.0]}, "real_yield"),
])
def test_treasury_tables(tmp_path, monkeypatch, mod, fname, col, fn):
    os.makedirs(tmp_path / "cache")
    last = pd.Timestamp.now(tz="UTC").year - 1            # кэш нь өнгөрсөн оны 12-р сарынх
    p = tmp_path / "cache" / fname
    pd.DataFrame(col, index=pd.DatetimeIndex([f"{last}-12-15"], tz="UTC")).to_parquet(p)
    os.utime(p, (1, 1))

    def get(url, timeout=60):
        if str(last + 1) in url:
            raise RuntimeError("404")
        return f'Date,"2 Yr","10 Yr","10 YR"\n12/31/{last},4.2,4.6,2.1\n'
    monkeypatch.setattr(um, "_get", get)
    assert getattr(mod, fn)(str(tmp_path)).index[-1] == pd.Timestamp(f"{last}-12-31", tz="UTC")


def test_by_year_never_leaves_a_hole():
    def fetch(y):
        if y == 2025:
            raise RuntimeError("timeout")
        return y
    assert um.by_year(range(2024, 2028), fetch) is None      # дундах он дутуу → цувралыг тасархай болгохгүй
    assert um.by_year(range(2026, 2028), fetch) == [2026, 2027]


def test_cot_change_uses_dates_not_rows():
    # Баярын үеийн жигд бус огноо: сүүлийн 3 мөр ердөө 7 хоногийг хамарна
    d = list(pd.date_range("2024-01-02", "2026-12-08", freq="7D")) + [pd.Timestamp(x) for x in ("2026-12-14", "2026-12-16", "2026-12-21")]
    df = pd.DataFrame({"date": d, "code": "099741", "name": "EURO FX", "oi": 100.0, "inst_net": 0.0,
                       "spec_net": [0.0] * (len(d) - 4) + [10.0, 40.0, 40.0, 50.0]})
    assert cot._contract_signal(df, "099741")["change_2w"] == pytest.approx(40.0)      # 12-21 (50%) − 12-08 (10%), 12-14 (40%) биш
