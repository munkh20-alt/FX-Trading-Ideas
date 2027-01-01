import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
# Тестүүд MT5 терминал руу холбогдохгүй (config.json-д price_source = auto байсан ч)
os.environ["FXBOT_PRICE_SOURCE"] = "yahoo"

import pytest  # noqa: E402

API_KEYS = ("FRED_API_KEY", "FMP_API_KEY", "FINNHUB_API_KEY", "TE_API_KEY", "CME_API_KEY")


@pytest.fixture(autouse=True)
def _isolate_external(monkeypatch, tmp_path):
    """Тестүүд хэрэглэгчийн API түлхүүр, MT5-ийн календарийн түүхийн файлыг ашиглахгүй (тодорхой үр дүн)."""
    for k in API_KEYS:
        monkeypatch.delenv(k, raising=False)
    from fivers_bot import econcal
    monkeypatch.setattr(econcal, "HIST_FILE", str(tmp_path / "no_history.json"))


@pytest.fixture(autouse=True)
def _no_network(monkeypatch):
    """Санамсаргүй сүлжээний дуудлага шууд алдаа өгнө (Treasury, CBOE, Yahoo мэдээ г.м. нөөц эх сурвалж тестийг удаашруулахгүй)."""
    import requests

    def blocked(*a, **k):
        raise requests.ConnectionError("тестэд сүлжээ хаалттай")
    monkeypatch.setattr(requests, "get", blocked)
    monkeypatch.setattr(requests.Session, "request", blocked)
    try:
        from curl_cffi import requests as curl              # yfinance нь requests биш, curl_cffi-ээр татдаг
    except ImportError:
        return
    monkeypatch.setattr(curl.Session, "request", blocked)


@pytest.fixture(autouse=True)
def _isolate_db(monkeypatch, tmp_path):
    """Тестүүд хэрэглэгчийн data/fxbot.db-д бичихгүй."""
    from fivers_bot import storage
    monkeypatch.setattr(storage, "DB_PATH", str(tmp_path / "test_fxbot.db"))


@pytest.fixture(autouse=True)
def _no_auto_ideas_run(monkeypatch):
    """Нийтийн горимын сервер (web.serve / asgi lifespan) тайлан хуучин бол `_auto_loop`-оор жинхэнэ `python -m fivers_bot ideas`
    процесс эхлүүлж, хэрэглэгчийн reports/ хавтсанд (тестийн Yahoo үнээр) тайлан бичдэг байсан — тестэд унтраана."""
    from fivers_bot import web
    monkeypatch.setattr(web, "_auto_loop", lambda: None)
