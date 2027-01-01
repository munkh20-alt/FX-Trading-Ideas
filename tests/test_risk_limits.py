"""Лотын дээд хязгаар: нийт алдагдлын 10%-ийн шал, SL-гүй нээлттэй позиц. 2027-01-01-ний шалгалтаар хоёулаа тооцогддоггүй
байсан: equity $90,200 (шал хүртэл $200) үед $1,349-ийн шинэ эрсдэл, SL-гүй 2 лот алттай үед $1,498 зөвшөөрч байв."""
import copy
import json
import os

import pytest

from fivers_bot import account as ac
from fivers_bot import risk
from fivers_bot.scenario import recalc
from fivers_bot.strategy import Idea

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
with open(os.path.join(ROOT, "config.json"), encoding="utf-8") as _fh:
    _CFG = json.load(_fh)


def _cfg(**acc):
    """$100,000-аар эхэлсэн данс: өдрийн хязгаар 3%, нийт 10%. Өнөөдөр алдагдалгүй."""
    c = copy.deepcopy(_CFG)
    c["account"].update({"initial_balance": 100000.0, "balance": 100000.0, "equity": 100000.0, "prev_day_balance": None,
                         "prev_day_equity": None, "day_pnl_usd": 0.0, "existing_open_risk_usd": 0.0, "source": "mt5",
                         "rules_verified": True, "daily_loss_limit_pct": 3.0, "max_loss_pct": 10.0}, **acc)
    c["risk"].update(max_total_open_risk_pct=2.5, max_share_of_daily_limit=0.5, max_share_of_total_room=0.5)
    return c


def _idea(**kw):
    d = dict(symbol="EURUSD", ticker="EURUSD=X", kind="forex", side="BUY", setup="PULLBACK", order_type="LIMIT", entry=1.1, stop=1.095,
             tp1=1.11, tp2=1.12, rr=2.0, score=90.0, grade="A", breakdown={}, reasons=[], expected_r=0.3, ev_low=0.2, evidence="OK",
             ev_grade="A")
    return Idea(**{**d, **kw})


def _run(cfg, n=4):
    ideas = [_idea() for _ in range(n)]
    return ideas, risk.allocate(ideas, cfg, {"EURUSD": {"symbol": "EURUSD"}}, {"EURUSD": 1.1})


@pytest.mark.parametrize("equity, most", [(90600.0, 300.0), (90200.0, 100.0), (91000.0, 500.0)])
def test_new_risk_stays_inside_half_the_room_above_the_total_loss_floor(equity, most):
    ideas, s = _run(_cfg(balance=equity, equity=equity))
    assert 0 < s["total_risk_usd"] <= most                       # шал $90,000: зайн тал хүртэл
    assert s["total_room_usd"] == equity - 90000.0


@pytest.mark.parametrize("equity", [90000.0, 89500.0])
def test_no_lots_at_or_below_the_total_loss_floor(equity):
    ideas, s = _run(_cfg(balance=equity, equity=equity))
    assert [i.lots for i in ideas] == [0, 0, 0, 0] and s["open_risk_cap_pct"] == 0
    assert all("Нийт алдагдлын" in i.warnings[-1] for i in ideas) and "Нийт алдагдлын" in s["risk_block"]


def test_floating_loss_counts_against_the_total_room():
    """Баланс бүтэн ч хөвөгч алдагдлаар equity шал руу ойртсон."""
    _, s = _run(_cfg(balance=100000.0, equity=90400.0))
    assert s["total_risk_usd"] <= 200.0


def test_open_position_risk_is_taken_from_the_same_room():
    _, s = _run(_cfg(balance=91000.0, equity=91000.0, existing_open_risk_usd=450.0))
    assert 0 < s["total_risk_usd"] <= 50.0                       # $1,000-ын тал 500 − нээлттэй 450
    _, s = _run(_cfg(balance=91000.0, equity=91000.0, existing_open_risk_usd=500.0))
    assert s["total_risk_usd"] == 0


def test_the_floor_follows_the_starting_balance_not_the_current_one():
    """Ашигтай данс: шал нь эхний балансаас 10% доор хэвээр."""
    _, s = _run(_cfg(balance=108000.0, equity=108000.0))
    assert s["total_room_usd"] == 18000.0 and s["risk_block"] == ""


def test_far_from_the_floor_nothing_changes():
    _, s = _run(_cfg())
    assert s["open_risk_cap_pct"] == 1.5                         # өдрийн $3,000-ын тал — өмнөх дүрэм


def test_account_without_mt5_data_uses_the_configured_balance():
    c = _cfg()
    for k in ("initial_balance", "equity", "source"):
        c["account"].pop(k)
    assert _run(c)[1]["total_room_usd"] == 10000.0


def test_no_new_lots_while_a_position_has_no_stop():
    ideas, s = _run(_cfg(positions_without_sl=["XAUUSD", "GBPUSD (SELL LIMIT)"]))
    assert [i.lots for i in ideas] == [0, 0, 0, 0]
    assert "XAUUSD" in ideas[0].warnings[-1] and "SL" in ideas[0].warnings[-1] and "XAUUSD" in s["risk_block"]


def test_no_new_lots_while_a_position_risk_cannot_be_measured():
    ideas, s = _run(_cfg(positions_unmeasured=["CUCUSD"]))
    assert [i.lots for i in ideas] == [0, 0, 0, 0] and "CUCUSD" in s["risk_block"]


def _last_read(**kw):
    """MT5-аас сүүлд уншсан тойм (account.snapshot-ийн хэлбэр)."""
    return {**{"created_utc": "2026-11-05T04:30:00+00:00", "stale": True, "account": {"balance": 91000.0, "equity": 90600.0},
               "rules": {"initial_balance": 100000.0}, "positions": [], "orders": [], "open_risk_usd": 0.0,
               "positions_without_sl": [], "positions_unmeasured": []}, **kw}


def _offline_cfg(snap):
    """MT5 хаалттай үеийн тохиргоо: config.json-ийн баланс + сүүлийн уншилт."""
    c = _cfg()
    for k in ("initial_balance", "equity", "source", "existing_open_risk_usd"):
        c["account"].pop(k)
    ac.apply_last_known(c, snap)
    return c


def test_last_known_account_still_limits_lots_while_mt5_is_closed():
    _, s = _run(_offline_cfg(_last_read()))
    assert s["total_room_usd"] == 600.0 and 0 < s["total_risk_usd"] <= 300.0
    assert s["remaining_daily_usd"] == 3000.0 and s["drawdown_warning"] is None    # өдрийн төсөвт хуучин equity орохгүй


def test_missing_stop_in_the_last_known_account_blocks_lots_and_says_when_it_was_read():
    c = _offline_cfg(_last_read(positions_without_sl=["XAUUSD"]))
    assert _run(c)[1]["total_risk_usd"] == 0
    assert "2026-11-05" in c["account"]["read_note"] and "MT5" in c["account"]["read_note"]


def test_ideas_command_applies_the_last_known_account_when_mt5_is_closed(monkeypatch, tmp_path):
    from fivers_bot import __main__ as m
    seen = {}
    monkeypatch.setattr(m, "HERE", str(tmp_path))
    monkeypatch.delenv("FXBOT_PUBLIC", raising=False)
    monkeypatch.setattr(ac, "load", lambda *a, **k: _last_read(error="терминал хаалттай"))
    monkeypatch.setattr(m, "run_ideas", lambda args, cfg: seen.update(cfg["account"]) or 0)
    assert m.main(["ideas", "--config", os.path.join(ROOT, "config.json")]) == 0
    assert seen["last_equity"] == 90600.0 and seen["initial_balance"] == 100000.0 and seen["source"] == "config"


def test_printed_report_shows_the_distance_to_the_floor(capsys):
    from datetime import datetime, timezone
    from fivers_bot.__main__ import print_report
    c = _cfg(balance=90600.0, equity=90600.0, positions_unmeasured=["CUCUSD"])
    print_report([], _run(c)[1], c, datetime(2027, 1, 1, tzinfo=timezone.utc), [], False)
    out = capsys.readouterr().out
    assert "шал хүртэл $600" in out and "CUCUSD" in out


def _report(cap):
    d = dict(symbol="EURUSD", kind="forex", side="BUY", setup="PULLBACK", order_type="LIMIT", entry=1.1, stop=1.095, tp1=1.11,
             tp2=1.12, rr=2.0, score=90.0, grade="A", lots=0, risk_usd=0, risk_pct=0, spread_r=0.01, expected_r=0.3,
             ev_method="segment")
    return {"summary": {"balance": 100000.0, "open_risk_cap_pct": cap}, "rates": {"EURUSD": 1.1}, "ideas": [d]}


def test_calculator_gives_no_lots_when_the_report_had_no_budget_left():
    """Төсөв 0% байхад тооцоолуур үүнийг «заагаагүй» гэж үзэж 2.5% хэрэглэдэг байсан."""
    assert recalc(_report(0.0), _CFG, {})["totals"]["new"]["risk_usd"] == 0
    assert recalc(_report(1.5), _CFG, {})["totals"]["new"]["risk_usd"] > 0
