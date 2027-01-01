"""Самбарын хуудасны жинхэнэ скриптийг Node дээр ажиллуулж шалгана (хөтөчгүй, сүлжээгүй)."""
import json
import os
import shutil
import subprocess

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
NODE = shutil.which("node")
pytestmark = pytest.mark.skipif(NODE is None, reason="Node алга")
HOSTILE = """EURUSD');alert("эвдлээ")//\\"><img src=x onerror=alert(1)>"""


def js(code: str):
    r = subprocess.run([NODE, os.path.join(HERE, "page_harness.js")], input=code, capture_output=True, text=True,
                       encoding="utf-8", timeout=60)
    assert r.returncode == 0, r.stderr[-2000:]
    return json.loads(r.stdout)


def idea(**kw) -> dict:
    i = {"symbol": "EURUSD", "kind": "forex", "side": "BUY", "setup": "PULLBACK", "order_type": "LIMIT", "entry": 1.1, "stop": 1.095,
         "tp1": 1.11, "tp2": 1.12, "rr": 2.0, "atr_h4": 0.002, "last_price": 1.101, "score": 80, "grade": "B", "lots": 0, "risk_pct": 0,
         "risk_usd": 0, "breakdown": {}, "reasons": [], "warnings": [], "news_windows": [], "macro": None}
    i.update(kw)
    return i


def test_page_script_starts_without_a_browser():
    assert js("esc('<b>')") == "&lt;b&gt;"


@pytest.mark.parametrize("value", ["XAUUSD", "EURUSD');alert(1)//", HOSTILE, "a\nb", "\\", "&#39;"])
def test_bank_view_names_reach_the_filter_as_plain_text(value):
    """2027-01-01: «EURUSD');код//» нэртэй дүгнэлт шүүлтүүрийн товчоор дамжин код ажиллуулдаг байсан."""
    row = {"source": "Evil", "published": "2026-12-20", "instrument": value, "target": 1.2, "url": "https://x.example"}
    calls = js(f"VW = [{json.dumps(row)}]; renderViews(); handlers(document.querySelector('#rsfilter').innerHTML)")
    assert calls == [["vwSet", "all"], ["vwSet", value]]


@pytest.mark.parametrize("warning, says", [
    ("SL-гүй позиц/захиалга байна (XAUUSD) — хэдийг алдаж болох нь тодорхойгүй тул SL тавих хүртэл шинэ лот гаргахгүй", "SL-гүй"),
    ("Нийт алдагдлын 10%-ийн шал хүртэл $600 үлдсэн — шинэ арилжаа хийхгүй", "нийт алдагдлын шал"),
    ("Өдрийн алдагдлын төсөв дууссан — өнөөдөр шинэ арилжаа хийхгүй", "өдрийн төсөв"),
])
def test_dashboard_names_the_real_reason_for_zero_lots(warning, says):
    assert says in js(f"noTradeReason({json.dumps(idea(warnings=['Спред өргөн байна', warning]))})")


@pytest.mark.parametrize("room, shown, ok", [(600.0, "$600", True), (0.0, "$0", False), (-250.0, "$0", False)])
def test_rules_table_shows_the_distance_to_the_total_loss_floor(room, shown, ok):
    s = {"balance": 90600, "daily_loss_limit_usd": 3000, "max_loss_usd": 10000, "profit_target_usd": 8000, "remaining_daily_usd": 3000,
         "total_risk_usd": 0, "total_risk_pct": 0, "open_risk_cap_pct": 0, "total_room_usd": room, "rules_verified": True}
    a = {"max_loss_pct": 10, "daily_loss_limit_pct": 3, "profit_target_pct": 8}
    html = js(f"REP = {json.dumps({'summary': s, 'account': a, 'ideas': []})}; renderRisk(); document.querySelector('#rules').innerHTML")
    row = next(r for r in html.split("<tr>") if "Нийт алдагдал" in r)
    assert shown in row and ("✓" in row) is ok


def test_settings_form_offers_the_total_loss_room_share():
    form = js("fillSettings({'risk.max_share_of_total_room': 0.5, _readonly: {}}); document.querySelector('#setfields').innerHTML")
    field = next(x for x in form.split("<label>") if 'data-k="risk.max_share_of_total_room"' in x)
    assert 'value="0.5"' in field


def test_card_and_journal_buttons_pass_values_as_plain_text():
    calls = js(f"handlers(card({json.dumps(idea(symbol=HOSTILE))}, 3))")
    assert ["openChart", HOSTILE] in calls and not [c for c in calls if c[0] in ("alert", "алдаа")]
    entry = {"id": HOSTILE, "symbol": "EURUSD", "side": "BUY", "created_utc": "2026-12-20T10:00:00", "status": "open", "note": HOSTILE}
    calls = js(f"renderJournal({{entries: [{json.dumps(entry)}], stats: {{}}}}); handlers(document.querySelector('#jtable').innerHTML)")
    assert ["jdel", HOSTILE] in calls and ["jset", HOSTILE, "note", "утга"] in calls
    assert not [c for c in calls if c[0] in ("alert", "алдаа")]


def _account(stale: bool, draw: str, *boxes: str) -> str:
    """MT5-ийн уншилттай самбарын хэсгийг зурж, хайрцгуудын HTML-ийг буцаана. Зохиомол данс: 2026-11-05-ны P/L −$640, өдрийн зай $2,460."""
    rep = {"summary": {"balance": 100000, "total_risk_usd": 0}, "account": {}, "ideas": [], "market": {}}
    rules = {"daily_loss_limit": 3100, "daily_room": 2460, "daily_used_pct": 21, "daily_floor_equity": 100240, "target_equity": 108000,
             "target_progress_pct": 41.7}
    live = {"calendar": [], "account": {"balance": 103340, "equity": 102700, "day_pnl": -640, "positions": 3, "orders": 2, "open_risk_usd": 1250,
                                        "stale": stale, "created_utc": "2026-11-05T04:30:00+00:00", "rules": rules}}
    return js(f"REP = {json.dumps(rep)}; LIVE = {json.dumps(live)}; document.querySelector('#deskbar').hidden = false; {draw}(); "
              + " + '|' + ".join(f"document.querySelector('{b}').innerHTML" for b in boxes))


PLACES = [("renderKpis", "#kpis"), ("renderDeskBar", "#deskbar"), ("renderRisk", "#riskkpis"), ("renderRail", "#rlrisk")]


@pytest.mark.parametrize("draw, box", PLACES)
def test_old_account_reading_is_not_called_today(draw, box):
    """MT5 хаалттай үед долоо хоногийн өмнөх уншилтын P/L, өдрийн зайг «өнөөдрийн» гэж харуулдаг байсан. Позицын эрсдэл нь огноотой."""
    html = _account(True, draw, box)
    assert "2,460" not in html and "640" not in html and "$1,210" not in html          # 1210 = 2460 − 1250, «хамгийн муу тохиолдол»
    assert "$1,250" in html and "11-05" in html and "MT5 хаалттай" in html


@pytest.mark.parametrize("draw, box", PLACES)
def test_fresh_account_reading_shows_the_room_left_today(draw, box):
    html = _account(False, draw, box)
    assert ("$2,460" in html or "$1,210" in html) and "11-05" not in html and "MT5 хаалттай" not in html


def test_balance_on_top_of_every_page_is_dated_when_old():
    assert "$103,340" in _account(True, "renderKpis", "#balchip") and "11-05" in _account(True, "renderKpis", "#balchip")
    assert "11-05" not in _account(False, "renderKpis", "#balchip")
