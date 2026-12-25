"""Алдааны текстийг нийтлэхэд аюулгүй болгоно.

requests-ийн алдаа бүтэн URL-ээ агуулдаг («401 … for url: https://finnhub.io/…?token=ТҮЛХҮҮР»). Эдгээр текст
api/macro.json, тайлан, GitHub Actions-ийн логоор НИЙТЭД гардаг тул API түлхүүрийг арилгаж байж бичнэ."""
from __future__ import annotations

import os
import re

_PARAM = re.compile(r"(?i)([?&](?:token|api_?key|access_?key|key|c|client_secret|password)=)[^&\s'\")]+")


def safe(e, limit: int = 160) -> str:
    """Алдааны текст, түлхүүргүй. Эхлээд түлхүүрийг арилгаж, ДАРАА нь товчилно."""
    t = _PARAM.sub(r"\1***", str(e))
    for name, val in os.environ.items():
        if name.upper().endswith(("_API_KEY", "_TOKEN", "_SECRET", "_PASSWORD")) and len(val) >= 6:
            t = t.replace(val, "***")
    return t[:limit]
