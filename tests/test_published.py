"""Нийтийн самбарт гарсан санааны байнгын бүртгэл ба бодит дүн. 2027-01-01-ний шалгалтаар: сүүлийн 48 тайлангаас бусад нь устдаг,
нийтэлсэн санааны дүнг хэн ч тооцдоггүй байсан."""
import json
import os
import shutil

import pandas as pd
import pytest

from fivers_bot import __main__ as cli
from fivers_bot import data as dm
from fivers_bot import review, storage, web

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DAY = "Шөнө барихгүй: Нью-Йоркийн 16:45-аас (своп бодогдохоос) өмнө хаана"


def _idea(symbol="EURUSD", side="BUY", **kw):
    sg = 1 if side == "BUY" else -1
    return {"symbol": symbol, "ticker": symbol + "=X", "kind": "forex", "side": side, "order_type": "MARKET", "setup": "PULLBACK", "entry": 1.1,
            "stop": 1.1 - sg * 0.005, "tp1": 1.1 + sg * 0.01, "tp2": 1.1 + sg * 0.015, "price_source": "yahoo", "lots": 0.0, "ev_grade": "D", **kw}


def _ledger(root, reports):
    p = root / review.LEDGER
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "a", encoding="utf-8") as fh:
        for t, ideas in reports:
            t = pd.Timestamp(t, tz="UTC")
            fh.write(json.dumps({"published": str(t), "report": f"ideas_{t:%Y%m%d_%H%M}.json", "created_utc": t.isoformat(), "ideas": ideas}) + "\n")
    return p


def _prices(hit=None, calls=None, missing=()):
    """Хажуу зах зээл; hit = {тикер: (лааны дугаар, [O, H, L, C])}; missing — үнэ нь алга тикер."""
    def fetch(ticker, start, source=None):
        if calls is not None:
            calls.append((ticker, source))
        if ticker in missing:
            return pd.DataFrame(columns=["Open", "High", "Low", "Close"])
        rows = [[1.1, 1.101, 1.099, 1.1]] * 96
        if ticker in (hit or {}):
            n, bar = hit[ticker]
            rows[n] = bar
        return pd.DataFrame(rows, columns=["Open", "High", "Low", "Close"], index=pd.date_range(start, periods=96, freq="h", tz="UTC"))
    return fetch


UP, DOWN = [1.1, 1.112, 1.1, 1.111], [1.1, 1.1, 1.09, 1.091]


def test_published_ideas_are_scored_from_the_permanent_record(tmp_path):
    """60 цаг дараалан (48-аас олон) гарсан 3 санаа. 12:00-д EURUSD TP1, GBPUSD SL-д хүрнэ, дараа нь үнэ хөдлөхгүй; USDJPY өдөр бүр
    цагаар хаагдана. Идэвхтэй байх хугацаанд давтагдсан санаа дахин тоологдохгүй."""
    hours = pd.date_range("2026-12-08 08:00", periods=60, freq="h")
    _ledger(tmp_path, [(h, [_idea(), _idea("GBPUSD"), _idea("USDJPY", hold_plan=DAY)]) for h in hours])
    d = review.review_published(str(tmp_path), fetch=_prices({"EURUSD=X": (12, UP), "GBPUSD=X": (12, DOWN)}))
    first = {r["symbol"]: r["status"] for r in reversed(d["rows"])}
    assert first == {"EURUSD": "WIN", "GBPUSD": "LOSS", "USDJPY": "TIME"}
    assert d["reports"] == 60 and d["since"] == "2026-12-08"
    assert d["summary"]["exits"] == {"WIN": 1, "LOSS": 1, "TIME": 3} and d["summary"]["pending"] == 2
    assert review.load_published(str(tmp_path))["summary"] == d["summary"]


def test_a_half_written_line_does_not_lose_the_record(tmp_path):
    p = _ledger(tmp_path, [("2026-12-08 08:00", [_idea()])])
    with open(p, "a", encoding="utf-8") as fh:
        fh.write('{"published": "2026-12-08 09:0\n[1]\n{"ideas": 5}\n')
    _ledger(tmp_path, [("2026-12-08 10:00", [_idea("GBPUSD")])])
    d = review.review_published(str(tmp_path), fetch=_prices())
    assert d["reports"] == 2 and {r["symbol"] for r in d["rows"]} == {"EURUSD", "GBPUSD"}


def test_order_of_the_lines_does_not_matter(tmp_path):
    """Компьютерийн цаг буцсан эсвэл хуучин мөр дараа нэмэгдсэн ч санааг гарсан цагаар нь дараалуулна."""
    _ledger(tmp_path, [("2026-12-08 10:00", [_idea(tp1=1.2)]), ("2026-12-08 08:00", [_idea()])])
    d = review.review_published(str(tmp_path), fetch=_prices({"EURUSD=X": (12, UP)}))
    assert [(r["file"], r["status"]) for r in d["rows"]] == [("ideas_20261208_0800.json", "WIN")]


def test_published_results_stay_out_of_the_private_forward_test(tmp_path, monkeypatch):
    saved = []
    monkeypatch.setattr(storage, "save_reviews", saved.append)
    _ledger(tmp_path, [("2026-12-08 08:00", [_idea()])])
    review.review_published(str(tmp_path), fetch=_prices({"EURUSD=X": (12, UP)}))
    assert saved == [] and review.load_summary(str(tmp_path)) == {}


def test_closed_ideas_are_not_fetched_again(tmp_path):
    _ledger(tmp_path, [("2026-12-08 08:00", [_idea(), _idea("GBPUSD", order_type="LIMIT", entry=1.05, stop=1.045, tp1=1.06)])])
    calls = []
    for _ in range(2):
        d = review.review_published(str(tmp_path), fetch=_prices({"EURUSD=X": (12, UP)}, calls))
    assert [c[0] for c in calls] == ["EURUSD=X", "GBPUSD=X", "GBPUSD=X"] and d["summary"]["all"]["n"] == 1 and d["summary"]["pending"] == 1


def test_an_unfinished_hour_does_not_decide_the_result(tmp_path):
    """Нийтлэгч HH:05-д ажилладаг: 5 минутын настай лаан дээр TP хүрсэн ч тэр цагтаа SL хүрч болно. Дүн нэг л удаа хадгалагддаг
    тул зөвхөн дууссан цагаар шийднэ."""
    now = pd.Timestamp.now(tz="UTC").floor("h")
    born = now - pd.Timedelta(hours=6)
    _ledger(tmp_path, [(born.strftime("%Y-%m-%d %H:%M"), [_idea()])])

    def fetch(last):
        idx = pd.date_range(born.floor("D"), now, freq="h")
        rows = [[1.1, 1.101, 1.099, 1.1]] * (len(idx) - 2) + last
        return lambda *_a: pd.DataFrame(rows, index=idx, columns=["Open", "High", "Low", "Close"])
    quiet = [1.1, 1.101, 1.099, 1.1]
    d = review.review_published(str(tmp_path), fetch=fetch([quiet, UP]))                  # одоо явж буй цаг
    assert [r["status"] for r in d["rows"]] == ["OPEN"]
    d = review.review_published(str(tmp_path), fetch=fetch([UP, quiet]))                  # дууссан цаг
    assert [r["status"] for r in d["rows"]] == ["WIN"]


def test_prices_are_downloaded_once_per_instrument(tmp_path):
    """Цаг тутмын ажил: хоногоор биш, хэрэгслээр нэг хүсэлт — бүртгэл уртсах тусам удаашрахгүй."""
    _ledger(tmp_path, [(f"2026-12-{d:02d} 08:00", [_idea(hold_plan=DAY)]) for d in (8, 9, 10)])
    calls = []
    d = review.review_published(str(tmp_path), fetch=_prices(calls=calls))
    assert d["summary"]["exits"]["TIME"] == 3 and calls == [("EURUSD=X", "yahoo")]


def test_broker_priced_idea_is_not_scored_with_yahoo_prices(tmp_path, monkeypatch):
    """MT5-ийн үнээр гарсан индексийн санааг MT5 хаалттай үед фьючерсийн үнээр дүгнэхгүй, MT5 нээгдэхийг хүлээнэ."""
    monkeypatch.setattr(dm, "_mt5_history", lambda *a, **k: None)
    monkeypatch.setattr(dm, "_history", lambda *a, **k: pytest.fail("Yahoo руу хандах ёсгүй"))
    _ledger(tmp_path, [(f"2026-12-08 0{h}:00", [_idea(price_source="mt5")]) for h in (7, 8, 9)])
    d = review.review_published(str(tmp_path))
    assert d["summary"]["all"]["n"] == 0 and d["summary"]["no_price"] == 1                                 # 3 удаа давтагдсан ч нэг санаа
    bars = _prices({"EURUSD=X": (12, UP)})("EURUSD=X", pd.Timestamp("2026-12-08"))
    monkeypatch.setattr(dm, "_mt5_history", lambda *a, **k: bars)
    monkeypatch.setitem(dm._MT5, "source", "auto")
    monkeypatch.setitem(dm._MT5, "cfg", True)
    assert review.review_published(str(tmp_path))["summary"]["exits"]["WIN"] == 1


def test_command_prints_the_result_on_its_last_line(tmp_path, monkeypatch, capsys):
    """Нийтлэгч сүүлийн мөрийг логтоо бичдэг."""
    monkeypatch.setattr(cli, "HERE", str(tmp_path))
    monkeypatch.setattr(review, "fetch_h1_since", _prices({"EURUSD=X": (12, UP)}, missing=["AUDUSD=X"]))
    cmd = ["published", "--config", os.path.join(ROOT, "config.json")]
    assert cli.main(cmd) == 0 and "алга" in capsys.readouterr().out
    _ledger(tmp_path, [("2026-12-08 08:00", [_idea(), _idea("USDJPY", hold_plan=DAY)])])
    _ledger(tmp_path, [("2027-01-08 08:00", [_idea("AUDUSD")])])                              # үнэ нь хараахан гараагүй
    assert cli.main(cmd) == 0
    out = capsys.readouterr().out.strip().splitlines()
    assert out[-1].startswith("Нийтэлсэн санаа: 2 хаагдсан, дундаж") and "95%" not in out[-1]        # 2 санаанаас завсар гаргахгүй
    ends = next(x for x in out if "TP1-д хүрсэн 1" in x)
    assert "цагаар хаагдсан 1" in ends and "үнэ хүлээж буй 1" in ends and not any("AUDUSD" in x for x in out)


def test_ideas_of_one_day_are_not_independent_evidence():
    """Нэг өдөр ижил чиглэлд гарсан 10 валютын дүн нэг л хөдөлгөөнийх: итгэлийн завсар 10 дахин олон санаа шиг нарийсахгүй."""
    def rows(copies):
        return [{"status": "WIN", "r": 1.0 if d % 2 else -0.5, "created": f"2026-12-{d + 1:02d} 08:00:00+00:00"} for d in range(20) for _ in range(copies)]
    one, ten = (review.summarize(rows(n))["all"] for n in (1, 10))
    assert ten["n"] == 200 and ten["ci_low"] == pytest.approx(one["ci_low"], abs=0.01)


def test_dashboard_serves_the_published_record_to_everyone(tmp_path, monkeypatch):
    monkeypatch.setattr(web, "REPORTS", str(tmp_path / "reports"))
    assert web.api_get("/api/published", {}, public=True) == (200, {}) and "/api/published" not in web.PRIVATE_GET
    _ledger(tmp_path, [("2026-12-08 08:00", [_idea()])])
    review.review_published(str(tmp_path), fetch=_prices({"EURUSD=X": (12, UP)}))
    code, body = web.api_get("/api/published", {}, public=True)
    assert code == 200 and body["summary"]["exits"]["WIN"] == 1 and "rows" not in body


@pytest.mark.skipif(shutil.which("node") is None, reason="Node алга")
class TestCard:
    DATA = {"time": "2027-01-01T13:00:00+00:00", "since": "2026-12-10", "reports": 87, "summary": {
        "all": {"n": 42, "wins": 17, "win_rate": 0.405, "avg_r": -0.051, "total_r": -2.1, "ci_low": -0.151, "ci_high": 0.049},
        "pending": 3, "expired": 5, "no_price": 2, "exits": {"WIN": 1, "LOSS": 6, "TIME": 35}, "verdict": "<b>батлагдаагүй"}}

    def _card(self, data):
        from test_page import js
        return js(f"publishedCard({json.dumps(data)})")

    def test_shows_how_published_ideas_really_ended(self):
        html = self._card(self.DATA)
        for text in ("2026-12-10-аас хойш компьютерээс нийтэлсэн", "42", "−0.051R", "[−0.151, +0.049]", "TP1-д хүрсэн 1", "SL 6", "цагаар хаагдсан 35"):
            assert text in html.replace("-0.051R", "−0.051R").replace("[-0.151", "[−0.151"), text
        assert "<b>батлагдаагүй" not in html and "үнэ хүлээж буй 2" in html

    def test_gives_no_interval_for_a_handful_of_ideas(self):
        """8 санааны [+0.23, +0.91] гэсэн завсар нотолгоо мэт харагдана."""
        a = {"n": 8, "wins": 6, "win_rate": 0.75, "avg_r": 0.572, "ci_low": 0.232, "ci_high": 0.911}
        html = self._card({**self.DATA, "summary": {**self.DATA["summary"], "all": a}})
        assert "+0.572R" in html and "0.232" not in html and "0.911" not in html

    def test_says_that_the_ideas_were_only_for_watching(self):
        """Бот эдгээр санаанд лот өгөөгүй: дүнг нь «бот ийм ашигтай арилжаа санал болгосон» гэж уншиж болохгүй."""
        a = self.DATA["summary"]["all"]
        html = self._card({**self.DATA, "summary": {**self.DATA["summary"], "by_mode": {"paper": a}}})
        assert "Хаагдсан 42 санааны 42 нь лот 0 (зөвхөн ажиглах)" in html
        assert "лот 0" not in self._card({**self.DATA, "summary": {**self.DATA["summary"], "by_mode": {"lots": a}}})

    @pytest.mark.parametrize("data", [None, {}, {"summary": None}, {"error": "x"}])
    def test_is_hidden_without_a_record(self, data):
        assert self._card(data) == ""

    def test_says_when_nothing_has_closed_yet(self):
        html = self._card({"since": "2027-01-01", "reports": 2, "summary": {"all": {"n": 0}, "pending": 2, "expired": 0, "exits": {}}})
        assert "Хаагдсан санаа алга" in html


def test_recent_futures_prices_are_requested_with_a_longer_window(monkeypatch):
    """2027-01-01: Yahoo фьючерсийн (GC=F, YM=F) сүүлийн хэдхэн хоногийн H1-ийг «no price data found» гэж хоосон буцаадаг, 2 долоо хоногоос
    урт хугацаа асуувал байдаг."""
    now = pd.Timestamp.now(tz="UTC").floor("h")

    def yahoo(ticker, start=None, **kw):
        if now - pd.Timestamp(start, tz="UTC") < pd.Timedelta(days=10):
            raise dm.DataError(f"{ticker}: no price data found")
        idx = pd.date_range(now - pd.Timedelta(days=12), now, freq="h")
        return pd.DataFrame({c: 1.0 for c in ("Open", "High", "Low", "Close")}, index=idx)
    monkeypatch.setattr(dm, "_history", yahoo)
    for ticker in ("GC=F", "GC=F/EURUSD=X"):
        got = dm.fetch_h1_since(ticker, now - pd.Timedelta(hours=30), "yahoo")
        assert len(got) == 30 and got.index[0] == now - pd.Timedelta(hours=29)                       # өмнөх лаа орохгүй
