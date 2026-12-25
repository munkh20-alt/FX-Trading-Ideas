import json
import os
import time

import pandas as pd
import pytest

from fivers_bot import cbank, nlp_news as nn
from fivers_bot.errtext import safe


@pytest.mark.parametrize("title", [
    "Boeing shares fall after audit finds defects", "San Francisco home prices rise", "Goldman Sachs raises forecast",
    "They told us that audiences grew", "France GDP grows", "Federer wins again", "Audi recalls cars",
    "Cadillac unveils SUV", "Bochum factory closes", "Pounding rain hits coast", "Hong Kong dollar peg holds"])
def test_no_false_currency_tags(title):
    assert cbank.tag_ccys(title) == []


@pytest.mark.parametrize("title,want", [
    ("EURUSD falls below 1.06", ["USD", "EUR"]), ("EUR/USD rises to 1.07", ["USD", "EUR"]),
    ("XAUUSD slips", ["USD", "XAU"]), ("Australian dollar rises on RBA", ["AUD"]),
    ("Loonie steady as firm US dollar restrains gains", ["USD", "CAD"]), ("U.S. Treasury yields rise", ["USD"]),
    ("ECB's Lagarde speaks", ["EUR"]), ("Swiss franc climbs", ["CHF"]), ("Yen eases after Bank of Japan holds", ["JPY"]),
    ("Gold climbs to a record", ["XAU"])])
def test_real_currency_tags(title, want):
    assert cbank.tag_ccys(title) == want


def test_pair_direction_without_slash():
    assert dict(nn.attribute("EURUSD falls")) == {"EUR": 1, "USD": -1}


def test_default_setting_is_not_risk_off():
    one = nn.LexiconScorer._one
    assert one("I set Windows Firewall to block every app by default")["risk_tone"] == 0
    assert one("Pakistan nears sovereign default")["risk_tone"] < 0


@pytest.mark.parametrize("title,ok", [
    ("I set Windows Firewall to block every app from the internet by default", False),
    ("APA Secures Five - Year Gas Pipeline Deal With AGL Energy", False), ("UK footballer signs deal", False),
    ("Moeen Ali and Alex Hales lose appeals over ECB block on Afghanistan T20 league", False),
    ("ECB keeps door open to another hike", True),
    ("RBA minutes flag inflation above 3 % until late 2027", True), ("Gold climbs as dollar slips", True),
    ("EUR/USD holds 1.0656", True), ("Central bank keeps policy unchanged", True)])
def test_relevance(title, ok):
    assert nn.relevant(title, "GDELT/x.com") is ok


def test_official_sources_are_not_filtered():
    assert nn.relevant("Speech at the annual dinner", "ECB")


def _now(h=0.0):
    return (pd.Timestamp.now(tz="UTC") - pd.Timedelta(hours=h)).isoformat()


def _age_cache(root, name):
    os.utime(os.path.join(root, "cache", name), (1, 1))


def test_one_failed_feed_does_not_empty_the_news(tmp_path, monkeypatch):
    root = str(tmp_path)
    monkeypatch.setattr(cbank, "_fetch", lambda url, timeout=30: (_ for _ in ()).throw(RuntimeError("403 Client Error")))
    good = [{"title": "Dollar steady before PCE data release", "link": "https://finance.yahoo.com/a", "time": _now(1),
             "publisher": "Reuters"}]
    monkeypatch.setattr(cbank, "yahoo_news", lambda: list(good))
    f = cbank.feeds(root)
    assert [n["title"] for n in f["news"]] == [good[0]["title"]]
    assert f["status"][cbank.YAHOO]["ok"] and not f["status"]["FXStreet"]["ok"]

    # дараа нь Yahoo ч унавал сүүлийн сайн мэдээ үлдэнэ, харин төлөв «амжилтгүй» болно
    monkeypatch.setattr(cbank, "yahoo_news", lambda: (_ for _ in ()).throw(RuntimeError("429")))
    _age_cache(root, "cbank_feeds.json")
    f = cbank.feeds(root)
    assert len(f["news"]) == 1 and not f["status"][cbank.YAHOO]["ok"] and f["status"][cbank.YAHOO]["last_ok"]


def test_kept_news_expires(tmp_path, monkeypatch):
    os.makedirs(tmp_path / "cache")
    old = {"items": [], "news": [{"title": "Old", "link": "https://x", "time": _now(100), "source": cbank.YAHOO}], "status": {}}
    (tmp_path / "cache" / "cbank_feeds.json").write_text(json.dumps(old), encoding="utf-8")
    _age_cache(str(tmp_path), "cbank_feeds.json")
    boom = lambda *a, **k: (_ for _ in ()).throw(RuntimeError("x"))      # noqa: E731
    monkeypatch.setattr(cbank, "_fetch", boom)
    monkeypatch.setattr(cbank, "yahoo_news", boom)
    assert cbank.feeds(str(tmp_path))["news"] == []


def test_yahoo_news_filters(monkeypatch):
    import yfinance as yf
    ts = int(time.time()) - 600

    class Search:
        def __init__(self, q, **k):
            self.news = [
                {"title": "Dollar eases as yuan lifts after truce", "link": "https://finance.yahoo.com/n/1", "publisher": "Reuters", "providerPublishTime": ts},
                {"title": "BC-US-Foreign Exchange table for today", "link": "https://finance.yahoo.com/n/2", "publisher": "AP", "providerPublishTime": ts},
                {"title": "Broker X wins best forex platform award", "link": "https://finance.yahoo.com/n/3", "publisher": "GlobeNewswire", "providerPublishTime": ts},
                {"title": "Dollar link that points somewhere else", "link": "javascript:alert(1)", "publisher": "x", "providerPublishTime": ts},
            ]
    monkeypatch.setattr(yf, "Search", Search)
    assert [n["link"] for n in cbank.yahoo_news()] == ["https://finance.yahoo.com/n/1"]


def test_cached_refresh_reports_real_status(tmp_path, monkeypatch):
    boom = lambda *a, **k: (_ for _ in ()).throw(RuntimeError("429 Too Many Requests"))      # noqa: E731
    monkeypatch.setattr(nn, "from_gdelt", boom)
    monkeypatch.setattr(nn, "from_central_banks", boom)
    df, meta = nn.refresh(str(tmp_path), scorer=nn.LexiconScorer())
    assert not meta["cached"] and not nn.health(df, meta)["ok"]
    df, meta = nn.refresh(str(tmp_path), scorer=nn.LexiconScorer())      # 2 дахь дуудлага кэшээс
    assert meta["cached"] and meta["sources"]["GDELT"]["ok"] is False
    assert not nn.health(df, meta)["ok"]


def test_health_flags_stale_headlines():
    df = pd.DataFrame({"published_utc": [pd.Timestamp.now(tz="UTC") - pd.Timedelta(hours=60)]})
    meta = {"sources": {"GDELT": {"ok": True, "n": 0}}}
    h = nn.health(df, meta)
    assert not h["ok"] and h["newest_age_h"] == pytest.approx(60, abs=0.2)


def test_headlines_have_no_duplicates():
    now = pd.Timestamp.now(tz="UTC")
    df = pd.DataFrame({"published_utc": [now, now, now], "source": "GDELT/a", "url": ["https://a", "https://b", "https://c"],
                       "title": ["RBA on tenterhooks over rates", "RBA on tenterhooks , over rates", "Yen slides"],
                       "ccy": ["", "", ""], "polarity": 0.0, "risk_tone": 0.0, "scorer": "lexicon"})
    assert len(nn.top_headlines(df, now + pd.Timedelta(minutes=5))) == 2


def test_api_key_never_reaches_published_errors(monkeypatch):
    msg = "401 Client Error: Unauthorized for url: https://finnhub.io/api/v1/news?category=forex&token=SECRETKEY9"
    assert "SECRETKEY9" not in safe(msg) and "category=forex" in safe(msg)
    monkeypatch.setenv("FRED_API_KEY", "abcdef123456")
    assert "abcdef123456" not in safe("error in header abcdef123456 value")
    assert "SECRETKEY9" not in safe(msg, 105)            # товчлол түлхүүрийн дундуур таарсан ч
