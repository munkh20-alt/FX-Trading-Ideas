"""Өдөртөө хаадаг (0 шөнө) санаанд тухайн өдрийн бодит дүнг харуулна. 2027-01-01-ний шалгалтаар: форекс, индексийн карт
«TP1 27–30%» гэж олон хоног барих тестийн хувийг харуулдаг байсан, өдөртөө хаахад бодит нь ≈2%."""
import json
import os
import shutil

import pandas as pd
import pytest

from fivers_bot import __main__ as cli
from fivers_bot.research import segment_table
from fivers_bot.scenario import recalc
from fivers_bot.strategy import Idea

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DAY = {"max_hold_nights": 0}
CAL = {"base_win_rate": 0.27, "avg_r": -0.1, "resolved": 9000, "by_kind": {"forex": {"n": 5000, "win_rate": 0.27, "avg_r": -0.12}}}
CURVE = {1.0: 0.45, 1.5: 0.35, 2.0: 0.27, 3.0: 0.18}
SEGS = {"forex|LIMIT|t2_n0": {"all": {"n": 1721, "avg": -0.0149, "se": 0.0232}, "test": {"avg": -0.02},
                              "exit": {"n": 1721, "tp": {"1": 0.12, "1.5": 0.04, "2": 0.016, "3": 0.002}, "sl": 0.115, "time": 0.869}}}


def _cfg():
    with open(os.path.join(ROOT, "config.json"), encoding="utf-8") as fh:
        return json.load(fh)


def _idea(rr=2.0, **kw):
    d = dict(symbol="EURUSD", ticker="EURUSD=X", kind="forex", side="BUY", setup="PULLBACK", order_type="LIMIT", entry=1.1, stop=1.095,
             tp1=1.1 + rr * 0.005, tp2=1.115, rr=rr, score=80.0, grade="B", breakdown={}, reasons=[])
    return Idea(**{**d, **kw})


def _attached(idea, segs=SEGS, prof=DAY):
    cfg = _cfg()
    ins = next(x for x in cfg["instruments"] if x["symbol"] == idea.symbol)
    cli._attach_costs_ev(idea, ins, cfg, CAL, CURVE, 0.04, None, segs, prof)
    return idea


def test_segments_measure_how_same_day_trades_end():
    """10 арилжаа: нэг нь 2R-д хүрсэн, хоёр нь SL, долоо нь цагаар хаагдсан. Шилдэг биш мөр тоологдохгүй."""
    flat = [0.3] * 7
    cols = {"t1_n0": [1.0, -1.0, -1.0, 1.0] + flat[1:], "t15_n0": [1.5, -1.0, -1.0] + flat, "t2_n0": [2.0, -1.0, -1.0] + flat,
            "t3_n0": [2.4, -1.0, -1.0] + flat}
    df = pd.DataFrame({"kind": "forex", "order": "LIMIT", "best": True, **cols})
    df = pd.concat([df, pd.DataFrame({"kind": "forex", "order": "LIMIT", "best": False, **{k: [2.0] * 5 for k in cols}})], ignore_index=True)
    weeks = pd.Series([f"2026-{n:02d}" for n in range(len(df))])
    seg = segment_table(df, {"train": weeks < "2026-05", "test": weeks >= "2026-05"}, weeks)["forex|LIMIT|t2_n0"]
    assert seg["exit"] == {"n": 10, "tp": {"1": 0.2, "1.5": 0.1, "2": 0.1, "3": 0.0}, "sl": 0.2, "time": 0.7}


def test_same_day_idea_carries_the_same_day_odds():
    i = _attached(_idea())
    assert (i.prob_tp1, i.prob_tp2, i.prob_sl, i.prob_n) == (0.016, 0.002, 0.115, 1721)
    assert i.hist_win_rate is None and i.hist_avg_r is None                 # олон хоногийн 27% хавсрагдахгүй
    assert i.expected_r == -0.0149 and i.ev_method == "segment"


@pytest.mark.parametrize("rr, p", [(1.5, 0.04), (1.75, 0.028), (1.4, 0.056)])
def test_odds_follow_the_distance_of_the_target(rr, p):
    assert _attached(_idea(rr)).prob_tp1 == pytest.approx(p, abs=1e-4)


def test_multi_day_idea_keeps_the_multi_day_odds():
    i = _attached(_idea(), prof={})
    assert i.prob_tp1 == 0.27 and i.prob_sl is None and i.hist_win_rate == 0.27


def test_same_day_idea_without_same_day_evidence_gets_no_ev():
    """Өдрийн тестийн дүн байхгүй бол олон хоногийн хувиар EV, магадлал зохиохгүй."""
    i = _attached(_idea(), segs={})
    assert i.prob_tp1 is None and i.expected_r is None and i.ev_low is None and i.evidence == "LOW"


def test_calculator_uses_the_same_day_odds():
    d = _attached(_idea()).to_dict()
    rep = {"summary": {"balance": 100000.0, "open_risk_cap_pct": 1.5}, "rates": {"EURUSD": 1.1}, "ideas": [d]}
    row = recalc(rep, _cfg(), {"min_rr": 3.0}, CAL, CURVE)["rows"][0]
    assert row["base"]["prob"] == 0.016 and row["new"]["rr"] == 3.0 and row["new"]["prob"] == 0.002


def test_console_prints_how_same_day_trades_end(capsys):
    from datetime import datetime, timezone
    from fivers_bot import risk
    cfg, i = _cfg(), _attached(_idea())
    i.breakdown = {k: 0 for k in cli.MAX}
    cli.print_report([i], risk.allocate([i], cfg, {}, {"EURUSD": 1.1}), cfg, datetime(2027, 1, 1, tzinfo=timezone.utc), [], False)
    line = next(x for x in capsys.readouterr().out.splitlines() if "TP1 1.6%" in x)
    assert "SL 12%" in line and "цагаар хаах 87%" in line and "1,721" in line


def test_shipped_research_results_cover_every_same_day_profile():
    with open(os.path.join(ROOT, "research_report.json"), encoding="utf-8") as fh:
        segs = json.load(fh)["segments"]
    for kind, p in _cfg()["strategy_profiles"].items():
        if isinstance(p, dict) and p.get("max_hold_nights") == 0:
            for order in ("LIMIT", "MARKET"):
                if p.get("allow_" + order.lower()):
                    ex = segs[f"{kind}|{order}|t2_n0"]["exit"]
                    assert ex["n"] >= 300 and ex["tp"]["2"] + ex["sl"] + ex["time"] == pytest.approx(1, abs=0.001)


@pytest.mark.skipif(shutil.which("node") is None, reason="Node алга")
class TestCard:
    PLAN = "Шөнө барихгүй: Нью-Йоркийн 16:45-аас (своп бодогдохоос) өмнө хаана"

    def _probs(self, **kw):
        from test_page import idea, js
        html = js(f"card({json.dumps(idea(**kw))}, 1)")
        return html.split('class="probs"')[1].split("</div>")[0] if 'class="probs"' in html else "", html

    def test_same_day_card_shows_target_stop_and_time_exit(self):
        probs, html = self._probs(hold_plan=self.PLAN, prob_tp1=0.016, prob_tp2=0.002, prob_sl=0.115, prob_n=1721)
        assert "TP1 1.6%" in probs and "TP2 0.2%" in probs and "SL 12%" in probs and "цагаар хаах 87%" in probs
        assert "1,721" in html

    def test_old_report_does_not_show_multi_day_odds_on_a_same_day_card(self):
        probs, html = self._probs(hold_plan=self.PLAN, prob_tp1=0.27, prob_tp2=0.18, hist_win_rate=0.27, hist_avg_r=-0.12, hist_n=5000)
        assert probs == "" and "27%" not in html

    def test_multi_day_card_is_unchanged(self):
        probs, html = self._probs(kind="metal", prob_tp1=0.27, prob_tp2=0.18, hist_win_rate=0.27, hist_avg_r=-0.12, hist_n=5000)
        assert "TP1 27%" in probs and "SL/хугацаа 73%" in probs and "<b>27%</b> — түүхэн тестээр" in html
