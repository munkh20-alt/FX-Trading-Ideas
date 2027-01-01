"""Гаднаас (GitHub-ийн cloud ажил) ирдэг банкны дүгнэлтийг ашиглахаас өмнө шалгана: зөвхөн ботын хэрэгсэл, зөв огноо,
тоон зорилт, http(s) холбоос. Алдаатай мөр ботыг зогсоохгүй, самбарт ч хүрэхгүй — хасагдана."""
import json
import os

import pytest

from fivers_bot.consensus import clean_views, known_symbols, load_views

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SYMBOLS = {"EURUSD", "XAUUSD", "SP500", "DAX40"}


def _v(**kw):
    v = {"source": "ING", "published": "2026-12-20", "instrument": "EURUSD", "target": 1.2, "url": "https://think.ing.com/a",
         "horizon": "2027-03", "note": "тайлбар"}
    v.update(kw)
    return {k: x for k, x in v.items() if x is not ...}


def _cfg():
    with open(os.path.join(ROOT, "config.json"), encoding="utf-8") as fh:
        return json.load(fh)


@pytest.mark.parametrize("given, kept_as", [("EURUSD", "EURUSD"), ("eurusd", "EURUSD"), ("EUR/USD", "EURUSD"),
                                            ("US500 (ES)", "SP500"), ("GER40", "DAX40")])
def test_known_instruments_are_kept_under_the_bots_own_name(given, kept_as):
    ok, bad = clean_views([_v(instrument=given)], SYMBOLS)
    assert [v["instrument"] for v in ok] == [kept_as] and bad == []


@pytest.mark.parametrize("instrument", ["EURUSD');alert(1)//", "x');fetch('//e.example/'+document.cookie);//", "<b>EURUSD</b>",
                                        "TSLA", "", "   ", None, 5, ["EURUSD"], ...])
def test_any_other_instrument_is_rejected(instrument):
    ok, bad = clean_views([_v(instrument=instrument)], SYMBOLS)
    assert ok == [] and len(bad) == 1


def test_text_after_a_valid_symbol_does_not_survive():
    ok, _ = clean_views([_v(instrument="EURUSD ');alert(1)//")], SYMBOLS)
    assert [v["instrument"] for v in ok] == ["EURUSD"]


@pytest.mark.parametrize("change", [
    {"published": "20.12.2026"}, {"published": 20261220}, {"published": ...},
    {"target": "1.20"}, {"target": float("nan")}, {"target": float("inf")}, {"target": -1.0}, {"target": 0}, {"target": True},
    {"target": ...},                                                    # чиг ч, зорилт ч алга
    {"target": ..., "bias": "up"}, {"kind": "blog"}, {"verified": "yes"},
    {"url": "javascript:alert(1)"}, {"url": "data:text/html,x"}, {"url": "https://"}, {"url": ...}, {"url": ["https://x.example"]},
    {"source": ...}, {"source": {"a": 1}}, {"source": "A" * 200}, {"source": "ING\x00"}, {"note": "x" * 5000}, {"note": 7},
    {"horizon": "h" * 300},
])
def test_malformed_fields_are_rejected(change):
    ok, bad = clean_views([_v(**change)], SYMBOLS)
    assert ok == [] and len(bad) == 1


def test_one_bad_row_does_not_cost_the_good_ones():
    ok, bad = clean_views(["текст", None, _v(), _v(instrument="TSLA"), _v(target=..., bias="bearish", kind="analyst", verified=False)],
                          SYMBOLS)
    assert [v.get("bias") for v in ok] == [None, "bearish"] and len(bad) == 3


@pytest.mark.parametrize("views", [None, {}, "x", 3])
def test_a_views_field_of_the_wrong_type_means_no_views(views):
    assert clean_views(views, SYMBOLS) == ([], [])


def test_rejection_reasons_name_the_source_without_repeating_hostile_text():
    _, bad = clean_views([_v(instrument="EURUSD');alert(1)//")], SYMBOLS)
    assert "ING" in bad[0] and "alert" not in bad[0]


def test_load_views_returns_checked_rows_only(tmp_path):
    p = tmp_path / "bank_views.json"
    p.write_text(json.dumps({"views": [_v(), _v(source="Evil", instrument="EURUSD');alert(1)//")]}), encoding="utf-8")
    ok, bad = load_views(str(p), SYMBOLS)
    assert [v["source"] for v in ok] == ["ING"] and len(bad) == 1
    assert load_views(str(tmp_path / "алга.json"), SYMBOLS) == ([], [])


def test_dashboard_views_endpoint_drops_hostile_rows(tmp_path, monkeypatch):
    from fivers_bot import web
    (tmp_path / "views").mkdir()
    (tmp_path / "views" / "bank_views.json").write_text(json.dumps({"views": [
        _v(source="ING"), _v(source="Evil", instrument="EURUSD');alert(1)//")]}), encoding="utf-8")
    with open(os.path.join(ROOT, "config.json"), encoding="utf-8") as fh:
        (tmp_path / "config.json").write_text(fh.read(), encoding="utf-8")
    monkeypatch.setattr(web, "HERE", str(tmp_path))
    status, rows = web.api_get("/api/views", {})
    assert status == 200 and [v["source"] for v in rows] == ["ING"]


def test_the_views_in_this_repository_all_pass():
    """Долоо хоногийн cloud ажил буруу мөр нэмбэл энэ тест унана (бот тэр мөрийг чимээгүй хасах байсан)."""
    for name in ("bank_views.json", "bank_views_archive.json"):
        with open(os.path.join(ROOT, "views", name), encoding="utf-8") as fh:
            views = json.load(fh)["views"]
        ok, bad = clean_views(views, known_symbols(_cfg()))
        assert bad == [] and len(ok) == len(views) > 0
