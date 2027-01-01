"""Санаа сонгохдоо MT5-ийн нээлттэй позиц, хүлээгдэж буй захиалгыг тооцох. 2027-01-01-ний шалгалтаар: сонголт зөвхөн шинэ
санаануудын хоорондын давхцлыг шалгадаг, хэдийн нээсэн EURUSD BUY-ийн дээр GBPUSD BUY-д лот өгч болдог байсан."""
import copy
import json
import os
import types

import pytest

from fivers_bot import account as ac
from fivers_bot.strategy import Idea, held_positions, select

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
with open(os.path.join(ROOT, "config.json"), encoding="utf-8") as _fh:
    _CFG = json.load(_fh)
BY = {i["symbol"]: i for i in _CFG["instruments"]}


def _idea(symbol, side="BUY", **kw):
    d = dict(symbol=symbol, ticker=symbol, kind=BY[symbol]["type"], side=side, setup="PULLBACK", order_type="LIMIT", entry=1.1, stop=1.095,
             tp1=1.11, tp2=1.12, rr=2.0, score=80.0, grade="C", breakdown={}, reasons=[], expected_r=0.3, ev_low=0.2, evidence="OK", ev_grade="C")
    return Idea(**{**d, **kw})


def _cfg(*open_):
    """open_: (символ, чиглэл, SL хүртэлх эрсдэл $) — балансын 1% = $1,000."""
    c = copy.deepcopy(_CFG)
    c["account"].update(balance=100000.0, open_positions=[{"symbol": s, "side": d, "risk_usd": r} for s, d, r in open_])
    return c


def _pick(ideas, cfg, corr=None):
    skipped = {}
    got = select(ideas, cfg, BY, corr, held=held_positions(cfg), skipped=skipped)
    return [i.symbol for i in got], skipped


def test_correlated_idea_is_not_chosen_on_top_of_an_open_position():
    corr = {("GBPUSD", "EURUSD"): (0.9, 0.85)}
    assert _pick([_idea("GBPUSD"), _idea("AUDCAD")], _cfg(("EURUSD", "BUY", 100)), corr)[0] == ["AUDCAD"]
    assert _pick([_idea("GBPUSD")], _cfg(("EURUSD", "SELL", 100)), corr)[0] == ["GBPUSD"]       # эсрэг тал — давхар биш
    assert _pick([_idea("GBPUSD")], _cfg(), corr)[0] == ["GBPUSD"]


def test_two_open_positions_fill_the_currency_side_limit():
    """USD-г хоёр удаа зарсан (EURUSD, AUDUSD BUY): гурав дахь USD зарах санаа орохгүй, USD худалдан авах нь орно."""
    c = _cfg(("EURUSD", "BUY", 100), ("AUDUSD", "BUY", 100))
    assert _pick([_idea("GBPUSD"), _idea("USDJPY", "BUY")], c)[0] == ["USDJPY"]


def test_real_open_risk_counts_toward_the_net_currency_limit():
    """EUR худалдан авсан позицын бодит эрсдэл 0.9%: EUR-ийг дахин 0.25%-иар авбал 1%-ийн хязгаар давна."""
    assert _pick([_idea("EURCAD")], _cfg(("EURUSD", "BUY", 900)))[0] == []
    assert _pick([_idea("EURCAD")], _cfg(("EURUSD", "BUY", 700)))[0] == ["EURCAD"]


def test_account_already_over_a_limit_does_not_block_unrelated_ideas():
    """USD-г гурван удаа авсан данс (хязгаар 2): USD оролцоогүй EURCAD-д хамаагүй, USD авах USDJPY-г л хаана."""
    c = _cfg(("EURUSD", "SELL", 100), ("GBPUSD", "SELL", 100), ("AUDUSD", "SELL", 100))
    assert _pick([_idea("EURCAD"), _idea("USDJPY")], c)[0] == ["EURCAD"]


def test_idea_that_reduces_an_oversized_currency_position_is_allowed():
    c = _cfg(("EURUSD", "SELL", 3000))                                     # USD +3%, хязгаар 1%
    assert _pick([_idea("AUDUSD", "BUY"), _idea("USDJPY", "BUY")], c)[0] == ["AUDUSD"]


def test_group_limit_counts_open_index_positions():
    c = _cfg(("NAS100", "BUY", 100), ("SP500", "BUY", 100))                 # US бүлэг ≤ 2
    assert _pick([_idea("US30", "SELL")], c)[0] == [] and _pick([_idea("US30", "SELL")], _cfg(("NAS100", "BUY", 100)))[0] == ["US30"]


def test_group_limit_covers_open_positions_in_symbols_the_bot_does_not_analyse():
    """IBXEUR хасагдсан хэрэгсэл ч DAX40-тэй нэг (EU) бүлэгт: бүлэг ≤ 1."""
    assert _pick([_idea("DAX40", "SELL")], _cfg(("IBXEUR", "BUY", 100)))[0] == []
    assert _pick([_idea("DAX40", "SELL")], _cfg(("UK100", "BUY", 100)))[0] == ["DAX40"]


@pytest.mark.parametrize("side", ["BUY", "SELL"])
def test_one_position_per_symbol(side):
    got, skipped = _pick([_idea("EURUSD", side)], _cfg(("EURUSD", "BUY", 100)))
    assert got == [] and "EURUSD" in next(iter(skipped))


def test_observation_ideas_ignore_open_positions():
    """Лот 0, зөвхөн ажиглах санаа нь эрсдэл нэмэхгүй тул хэвээр харагдана."""
    watch = _idea("EURUSD", expected_r=-0.1, evidence="LOW")
    assert _pick([watch], _cfg(("EURUSD", "BUY", 100)))[0] == ["EURUSD"]


def test_skipped_ideas_name_the_open_position():
    _, skipped = _pick([_idea("GBPUSD")], _cfg(("EURUSD", "BUY", 100)), {("GBPUSD", "EURUSD"): (0.9, 0.85)})
    assert list(skipped) == ["GBPUSD BUY"] and "EURUSD BUY" in skipped["GBPUSD BUY"] and "0.90" in skipped["GBPUSD BUY"]


def test_ideas_that_clash_with_each_other_are_not_blamed_on_open_positions():
    _, skipped = _pick([_idea("GBPUSD"), _idea("EURUSD", score=70)], _cfg(("AUDCAD", "BUY", 100)), {("EURUSD", "GBPUSD"): (0.9, 0.9)})
    assert skipped == {}


def test_positions_outside_the_analysed_symbols_still_count():
    """Ботын шинжилдэггүй хэрэгсэл: хасагдсан XAUEUR, жагсаалтад огт байхгүй USDMXN ч валютын тооцоонд орно."""
    held = {h.symbol: (h.kind, h.side, h.risk_pct) for h in held_positions(_cfg(("XAUEUR", "BUY", 500), ("USDMXN", "SELL", 250)))}
    assert held == {"XAUEUR": ("metal", "BUY", 0.5), "USDMXN": ("forex", "SELL", 0.25)}


def test_account_snapshot_supplies_positions_and_pending_orders():
    _snap = pytest.importorskip("test_account", reason="дансны хувийн тест нийтийн репод байхгүй")._snap
    cfg = {"account": {"balance": 1}}
    ac.apply_to_config(cfg, _snap())
    assert cfg["account"]["open_positions"] == [
        {"symbol": "EURUSD", "side": "SELL", "risk_usd": 400.0}, {"symbol": "XAUUSD", "side": "BUY", "risk_usd": None},
        {"symbol": "GBPUSD", "side": "SELL", "risk_usd": 500.0}]


@pytest.fixture
def pipeline(monkeypatch, tmp_path, capsys):
    """Бүх дамжлагыг (өгөгдөл → санаа → сонголт → лот → тайлан) хиймэл үнээр, түр хавтаст ажиллуулна."""
    from fivers_bot import __main__ as m
    monkeypatch.setattr(m, "HERE", str(tmp_path))

    def run(cfg):
        cfg["risk"]["require_positive_ev"] = False                     # хиймэл үнэнд түүхэн EV байхгүй
        args = types.SimpleNamespace(synthetic=True, seed=1, no_cot=True, no_news=True, balance=None)
        assert m.run_ideas(args, cfg) == 0
        f = sorted((tmp_path / "reports").iterdir())[-1]
        rep = json.loads(f.read_text(encoding="utf-8"))
        f.unlink()
        return rep
    return run


def test_report_skips_an_idea_that_repeats_an_open_position_and_says_why(pipeline):
    before = pipeline(_cfg())
    first = next(i for i in before["ideas"] if i["kind"] == "forex")
    after = pipeline(_cfg((first["symbol"], first["side"], 200)))
    assert first["symbol"] not in [i["symbol"] for i in after["ideas"]]
    note = next(n for n in after["institutional_notes"] if "Нээлттэй позицтой давхцах" in n)
    assert f'{first["symbol"]} {first["side"]}' in note and not any("Нээлттэй позицтой" in n for n in before["institutional_notes"])


def test_correlation_is_measured_for_open_symbols_that_have_no_idea(pipeline, monkeypatch):
    from fivers_bot import __main__ as m
    measured = []
    monkeypatch.setattr(m.chartm, "stress_correlation", lambda d: measured.append(set(d)) or {})
    pipeline(_cfg())
    quiet = sorted(set(BY) - measured[0])[0]                            # энэ удаа санаа гараагүй хэрэгсэл
    pipeline(_cfg((quiet, "BUY", 100)))
    assert measured[1] - measured[0] == {quiet}


def test_report_says_when_the_account_was_last_read(pipeline):
    c = _cfg()
    c["account"]["read_note"] = "MT5 данс одоо уншигдаагүй: 2026-11-05"
    assert "MT5 данс одоо уншигдаагүй: 2026-11-05" in pipeline(c)["institutional_notes"]
