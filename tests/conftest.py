import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


@pytest.fixture(autouse=True)
def _no_network(monkeypatch):
    """Тест сүлжээнд хандахгүй: санамсаргүй дуудлага шууд алдаа өгнө."""
    import requests

    def blocked(*a, **k):
        raise requests.ConnectionError("тестэд сүлжээ хаалттай")
    monkeypatch.setattr(requests, "get", blocked)
    monkeypatch.setattr(requests.Session, "request", blocked)
    for k in ("FINNHUB_API_KEY", "FRED_API_KEY", "FMP_API_KEY", "TE_API_KEY"):
        monkeypatch.delenv(k, raising=False)
