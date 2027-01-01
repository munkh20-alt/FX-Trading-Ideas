"""Барих хугацааны хязгааргүй төрлийн (металл) лотын шүүлтүүр. 2027-01-01-ний шалгалтаар: XAU/XAG/CUC, BUY/SELL бүгд нэг
дундаж магадлал авч, давхцсан арилжаануудыг хараат бус нотолгоо гэж тоолдог байсан. Одоо лот авахад ХОЁУЛАА хэрэгтэй:
металлын нийт дүн ба тухайн хэрэгсэл+чиглэлийн дүнгийн 95%-ийн доод хязгаар (долоо хоногоор бүлэглэсэн) > 0."""
import json
import os
import shutil

import pandas as pd
import pytest

from fivers_bot import __main__ as cli
from fivers_bot import risk
from fivers_bot.research import RULES, analyze, segment_table
from fivers_bot.scenario import recalc
from fivers_bot.strategy import Idea

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CAL = {"base_win_rate": 0.36, "avg_r": 0.08, "resolved": 9000, "by_kind": {"metal": {"n": 1100, "win_rate": 0.45, "avg_r": 0.2}}}
CURVE = {1.0: 0.6, 1.5: 0.5, 2.0: 0.45, 3.0: 0.3}
GOOD = {"n": 600, "avg": 0.3, "se": 0.1, "win": 0.5, "tp": {"1": 0.6, "1.5": 0.5, "2": 0.45, "3": 0.3}}
WEAK = {"n": 660, "avg": 0.084, "se": 0.084, "win": 0.4, "tp": {"1": 0.55, "1.5": 0.45, "2": 0.37, "3": 0.25}}
BAD = {"n": 79, "avg": -0.353, "se": 0.173, "win": 0.25, "tp": {"1": 0.4, "1.5": 0.3, "2": 0.24, "3": 0.14}}


def _cfg():
    with open(os.path.join(ROOT, "config.json"), encoding="utf-8") as fh:
        return json.load(fh)


def _idea(symbol="XAUUSD", side="BUY", **kw):
    sg = 1 if side == "BUY" else -1
    d = dict(symbol=symbol, ticker=symbol, kind="metal", side=side, setup="PULLBACK", order_type="MARKET", entry=3900.0, stop=3900.0 - sg * 40,
             tp1=3900.0 + sg * 80, tp2=3900.0 + sg * 120, rr=2.0, score=80.0, grade="A", breakdown={}, reasons=[])
    return Idea(**{**d, **kw})


def _attach(idea, pool, cells, curve=CURVE):
    cfg = _cfg()
    ins = next(x for x in cfg["instruments"] if x["symbol"] == idea.symbol)
    segs = {"metal|*|t2": {"all": pool, "cells": cells}} if pool else {}
    cli._attach_costs_ev(idea, ins, cfg, CAL, curve, 0.04, None, segs, cfg["strategy_profiles"]["metal"])
    return idea


def _gated(i):
    return risk.ev_gate_fails(i, _cfg()["risk"])


def test_strong_gold_alone_does_not_open_the_gate():
    """Алт BUY өөрөө +0.50R ч металлын нийт дүн батлагдаагүй (доод хязгаар < 0) бол лот 0; EV нь хоёрын муугаар."""
    i = _attach(_idea(), WEAK, {"XAUUSD|BUY": {**GOOD, "n": 159, "avg": 0.498, "se": 0.135}})
    assert i.expected_r == 0.084 and i.ev_low == pytest.approx(0.084 - 1.96 * 0.084, abs=1e-4)
    assert i.evidence == "LOW" and _gated(i)


def test_losing_symbol_side_is_blocked_even_when_metals_win_overall():
    i = _attach(_idea("XAGUSD", "SELL", entry=50.0, stop=51.0, tp1=48.0, tp2=47.0), GOOD, {"XAGUSD|SELL": BAD})
    assert i.expected_r == -0.353 and i.prob_tp1 == 0.24 and i.prob_n == 79 and _gated(i)
    assert i.prob_of == "XAGUSD SELL"


def test_gate_opens_when_the_group_and_the_symbol_side_are_both_proven():
    i = _attach(_idea(), GOOD, {"XAUUSD|BUY": {**GOOD, "n": 159, "avg": 0.4, "se": 0.12}})
    assert i.expected_r == 0.3 and i.ev_low == pytest.approx(0.3 - 1.96 * 0.1, abs=1e-4)      # хоёр доод хязгаарын бага нь
    assert i.evidence == "OK" and not _gated(i)


def test_symbol_side_needs_its_own_proof():
    """Металлын нийт дүн батлагдсан ч энэ хэрэгсэл+чиглэлийн дүн тодорхойгүй (+0.35R ± 0.59) бол лот 0."""
    i = _attach(_idea(), GOOD, {"XAUUSD|BUY": {**GOOD, "n": 60, "avg": 0.35, "se": 0.3}})
    assert i.expected_r == 0.3 and i.ev_low == pytest.approx(0.35 - 1.96 * 0.3, abs=1e-4) and i.evidence == "LOW" and _gated(i)


@pytest.mark.parametrize("cells", [{}, {"XAUUSD|BUY": {**GOOD, "n": 29}}])
def test_too_few_trades_for_the_symbol_side_is_not_evidence(cells):
    i = _attach(_idea(), GOOD, cells)
    assert i.evidence == "LOW" and _gated(i)


def test_without_research_results_there_is_no_evidence():
    """Судалгааны дүнгүй үед хуучин нийлмэл хувиар (45%) лот гарахгүй."""
    i = _attach(_idea(), None, {})
    assert i.evidence == "LOW" and _gated(i)


def _trades(copies):
    """40 долоо хоног: 20-д нь +2R, 20-д нь −1R (дундаж +0.5R), долоо хоног бүрд `copies` давхар ижил арилжаа."""
    rows = [{"kind": "metal", "order": "MARKET", "best": True, "symbol": "XAUUSD", "side": 1, "week": f"2026-{w:02d}", "t2": 2.0 if w % 2 else -1.0}
            for w in range(40) for _ in range(copies)]
    df = pd.DataFrame(rows)
    return df, {"train": df.week < "2026-20", "test": df.week >= "2026-20"}, df.week


def test_overlapping_trades_do_not_add_evidence():
    one, ten = (segment_table(*_trades(n))["metal|*|t2"]["cells"]["XAUUSD|BUY"] for n in (1, 10))
    assert (one["n"], ten["n"]) == (40, 400) and one["avg"] == ten["avg"] == 0.5
    assert ten["se"] == pytest.approx(one["se"], rel=0.02) and ten["se"] > 0.2        # хараат бус гэвэл 0.075 болох байсан


def test_trades_that_overlap_for_weeks_do_not_add_evidence():
    """Металлын арилжаа 10 хүртэл ажлын өдөр нээлттэй: зэргэлдээ долоо хоногийн дүн нэг л хөдөлгөөнийх байж болно."""
    df, parts, w = _trades(1)
    df["t2"] = [2.0 if n // 4 % 2 else -1.0 for n in range(40)]                       # 4 долоо хоногоор дараалан ижил дүн
    assert segment_table(df, parts, w)["metal|*|t2"]["cells"]["XAUUSD|BUY"]["se"] > 0.45     # долоо хоногоор тооцвол 0.24


def test_calculator_gives_no_lot_when_evidence_is_weak():
    """Дундаж нь эерэг (+0.084R) ч батлагдаагүй санаанд тооцоолуур ч лот өгөхгүй."""
    d = _attach(_idea(), WEAK, {"XAUUSD|BUY": {**GOOD, "n": 159, "avg": 0.498, "se": 0.135}}).to_dict()
    rep = {"summary": {"balance": 100000.0, "open_risk_cap_pct": 1.5}, "rates": {"EURUSD": 1.1}, "ideas": [d]}
    assert recalc(rep, _cfg(), {}, CAL, CURVE)["rows"][0]["new"]["lots"] == 0.0


def test_swap_is_blamed_only_when_it_really_turns_the_result_negative():
    """Своп 0.05R орчим: −0.01R дүнг своп сөрөг болгосон, −0.353R-ийг үгүй."""
    def hint(avg):
        return _attach(_idea(), GOOD, {"XAUUSD|BUY": {**GOOD, "n": 100, "avg": avg}}).action_hint
    assert "Своп" in hint(-0.01) and not hint(-0.353)


def test_cells_separate_symbols_and_sides_and_keep_their_hit_rates():
    df, parts, w = _trades(1)
    df.loc[df.index >= 30, "symbol"] = "XAGUSD"
    df.loc[df.index >= 24, "side"] = -1
    hits = {t: (df.t2 >= 2.0) for t in (1.0, 1.5, 2.0, 3.0)}
    g = segment_table(df, parts, w, hits)["metal|*|t2"]
    assert {k: v["n"] for k, v in g["cells"].items()} == {"XAUUSD|BUY": 24, "XAUUSD|SELL": 6, "XAGUSD|SELL": 10} and g["all"]["n"] == 40
    assert g["cells"]["XAGUSD|SELL"]["tp"] == {"1": 0.5, "1.5": 0.5, "2": 0.5, "3": 0.5}


def test_hit_rates_are_measured_before_costs():
    """2R-д хүрсэн арилжаа зардлын дараа 1.9R болдог ч «TP-д хүрсэн» хэвээр."""
    n = 120
    t = pd.date_range("2025-01-06", periods=n, freq="2D", tz="UTC")
    y = [2.0 if k % 4 == 0 else -1.0 for k in range(n)]
    df = pd.DataFrame({"time": t.astype(str), "symbol": "XAUUSD", "kind": "metal", "order": "MARKET", "setup": "PULLBACK", "side": 1, "score": 80.0,
                       "best": True, "hour": 8, "dow": 1, "adx": 25.0, "rsi": 50.0, "atr_ratio": 1.0, "t_d1": 1, "w1": 1, "sweep": 0, "bos": 0,
                       "chart": 0, "rr_pts": 0, "kind_rr": 2.0, "spread_r": 0.05, "comm_r": 0.0, "swap_night_r": 0.0, "str_diff": 0.0,
                       **{r: y for r in RULES}, **{"c_" + r: 0.1 for r in RULES}})
    cell = analyze(df)["segments"]["metal|*|t2"]["cells"]["XAUUSD|BUY"]
    assert cell["tp"]["2"] == 0.25 and cell["avg"] == pytest.approx(-0.35)              # 0.25·2 − 0.75 − 0.1 зардал


def test_calculator_uses_the_measured_odds_of_the_symbol_side():
    d = _attach(_idea("XAGUSD", "SELL", entry=50.0, stop=51.0, tp1=48.0, tp2=47.0), GOOD, {"XAGUSD|SELL": BAD}).to_dict()
    rep = {"summary": {"balance": 100000.0, "open_risk_cap_pct": 1.5}, "rates": {"EURUSD": 1.1}, "ideas": [d]}
    row = recalc(rep, _cfg(), {}, CAL, CURVE)["rows"][0]
    assert row["base"]["prob"] == 0.24 and row["base"]["ev_r"] == -0.353


def test_shipped_research_results_cover_every_metal_and_side():
    with open(os.path.join(ROOT, "research_report.json"), encoding="utf-8") as fh:
        g = json.load(fh)["segments"]["metal|*|t2"]
    metals = [i["symbol"] for i in _cfg()["instruments"] if i["type"] == "metal"]
    assert set(g["cells"]) == {f"{s}|{d}" for s in metals for d in ("BUY", "SELL")}
    assert sum(c["n"] for c in g["cells"].values()) == g["all"]["n"] and set(g["all"]["tp"]) == {"1", "1.5", "2", "3"}


@pytest.mark.skipif(shutil.which("node") is None, reason="Node алга")
def test_card_names_the_measured_group():
    """Картын хувь аль бүлгийнх болохоо хэлнэ: бүх металлын биш, энэ хэрэгсэл, чиглэлийнх."""
    from test_page import idea, js
    i = idea(kind="metal", symbol="XAGUSD", side="SELL", prob_tp1=0.24, prob_tp2=0.14, prob_of="XAGUSD SELL", prob_n=79, hist_win_rate=0.24,
             hist_avg_r=-0.35, hist_n=79, expected_r=-0.353, ev_method="segment")
    html = js(f"card({json.dumps(i)}, 1)")
    assert "Түүхэн магадлал (XAGUSD SELL, 79 санаа)" in html and "түүхэн тестээр XAGUSD SELL 79 санаанаас" in html
    assert "ижил төрлийн" not in html and "R:R − зардал" not in html                   # EV нь томьёо биш, хэмжсэн дундаж


def test_console_names_the_measured_group(capsys):
    from datetime import datetime, timezone
    cfg, i = _cfg(), _attach(_idea("XAGUSD", "SELL", entry=50.0, stop=51.0, tp1=48.0, tp2=47.0), GOOD, {"XAGUSD|SELL": BAD})
    i.breakdown = {k: 0 for k in cli.MAX}
    cli.print_report([i], risk.allocate([i], cfg, {}, {"EURUSD": 1.1}), cfg, datetime(2027, 1, 1, tzinfo=timezone.utc), [], False)
    line = next(x for x in capsys.readouterr().out.splitlines() if "Түүхэн магадлал" in x)
    assert "XAGUSD SELL" in line and "79" in line and "TP1 24%" in line
