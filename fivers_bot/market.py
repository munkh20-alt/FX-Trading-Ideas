"""Самбарын «Зах зээл», «Календарь», «График», «Эх сурвалж», «Тохиргоо» дэлгэцүүдэд зориулсан өгөгдөл.

Энд шинэ арилжааны логик байхгүй — зөвхөн аль хэдийн тооцсон зүйлсийг харуулахад бэлтгэнэ.
"""
import glob
import json
import os
from datetime import datetime, timedelta, timezone
from typing import Dict, List, Optional

import pandas as pd

from . import chart as chartm
from . import indicators as ind
from .errtext import safe


def _r(v, n=4):
    return None if v is None or v != v else round(float(v), n)


def snapshot(insts: List[dict], data: dict, ideas: list, corr: dict, events: Optional[list], now: datetime) -> dict:
    """Тайланд хадгалах зах зээлийн агшин зураг: хэрэгсэл бүрийн өөрчлөлт/хэлбэлзэл/чиг, корреляцийн матриц, календарь."""
    best = {i.symbol: i for i in ideas}
    rows = []
    for inst in insts:
        s = inst["symbol"]
        if s not in data:
            continue
        d1, _h4, live = data[s][0], data[s][1], data[s][2]
        if len(d1) < 210:
            continue
        c = d1["Close"]
        e50, e200 = ind.ema(c, 50).iloc[-1], ind.ema(c, 200).iloc[-1]
        atr = ind.atr(d1).iloc[-1]
        trend = 1 if c.iloc[-1] > e50 > e200 else -1 if c.iloc[-1] < e50 < e200 else 0
        i = best.get(s)
        rows.append({"symbol": s, "kind": inst["type"], "last": _r(live, 6),
                     "chg_1d": _r(100 * (live / c.iloc[-1] - 1), 2), "chg_5d": _r(100 * (live / c.iloc[-6] - 1), 2),
                     "chg_20d": _r(100 * (live / c.iloc[-21] - 1), 2), "atr_pct": _r(100 * atr / live, 2),
                     "rsi_d1": _r(ind.rsi(c).iloc[-1], 0), "trend_d1": trend, "trend_w1": int(chartm.weekly_trend(d1)),
                     "idea_side": i.side if i else None, "idea_score": _r(i.score, 0) if i else None,
                     "idea_grade": i.grade if i else None, "regime": i.regime if i else None})
    # Корреляцийн матриц — хамгийн өндөр оноотой 12 хүртэл санааны хэрэгслээр
    syms = [i.symbol for i in sorted(ideas, key=lambda x: -x.score)[:12]]
    c60 = lambda v: v[0] if isinstance(v, (tuple, list)) else v  # noqa: E731 — stress_correlation: (ρ60, ρ20)
    matrix = [[1.0 if a == b else c60(corr.get((a, b))) for b in syms] for a in syms]
    cal = calendar_rows(events, now)
    return {"instruments": rows, "corr_symbols": syms, "corr_matrix": matrix, "calendar": cal,
            "calendar_ok": events is not None}


def chart_payload(root: str, symbol: str, tf: str, bars: int = 220) -> dict:
    """Нэг хэрэгслийн лаа + EMA + D1 дэмжлэг/эсэргүүцэл. tf: d1 | h4 | h1."""
    from . import data as dm
    with open(os.path.join(root, "config.json"), encoding="utf-8") as fh:
        cfg = json.load(fh)
    inst = next((i for i in cfg["instruments"] if i["symbol"] == symbol), None)
    if inst is None:
        raise ValueError("Символ олдсонгүй")
    d1, h4, h1 = dm.fetch_live(inst["ticker"])
    df = {"d1": d1, "h4": h4, "h1": h1}.get(tf, h4)
    e = ind.enrich(df).iloc[-bars:]
    atr_d1 = ind.atr(d1).iloc[-1]
    levels = sorted(chartm.sr_levels(d1, atr_d1), key=lambda x: -x["touches"])[:8]
    return {"symbol": symbol, "tf": tf, "source": dm.LAST_SOURCE.get(inst["ticker"], "yahoo"),
            "t": [int(x.timestamp()) for x in e.index],
            "o": [_r(v, 6) for v in e["Open"]], "h": [_r(v, 6) for v in e["High"]],
            "l": [_r(v, 6) for v in e["Low"]], "c": [_r(v, 6) for v in e["Close"]],
            "ema50": [_r(v, 6) for v in e["ema50"]], "ema200": [_r(v, 6) for v in e["ema200"]],
            "rsi": _r(e["rsi"].iloc[-1], 1), "adx": _r(e["adx"].iloc[-1], 1), "atr": _r(e["atr"].iloc[-1], 6),
            "rsi_s": [_r(v, 2) for v in e["rsi"]], "atr_s": [_r(v, 6) for v in e["atr"]],
            "fvg": _fvg(df),
            "levels": [{"level": _r(x["level"], 6), "touches": x["touches"]} for x in levels]}


def _fvg(df) -> dict:
    """Сүүлийн хаагдсан лаануудын fair value gap бүс (chart.smc_features) — {"bull": [доод, дээд] | None, "bear": ...}."""
    try:
        s = chartm.smc_features(df.iloc[:-1])
    except Exception:  # noqa: BLE001
        return {"bull": None, "bear": None}
    z = lambda v: [_r(v[0], 6), _r(v[1], 6)] if v else None  # noqa: E731
    return {"bull": z(s.get("fvg_bull")), "bear": z(s.get("fvg_bear"))}


def _mtime(path: str) -> Optional[str]:
    try:
        return datetime.fromtimestamp(os.path.getmtime(path), timezone.utc).isoformat()
    except OSError:
        return None


def calendar_rows(events, now) -> list:
    """Самбарын календарь: −12 цагаас +7 хоног хүртэлх өндөр/дунд нөлөөтэй мэдээ."""
    cal = []
    if events:
        lo, hi = pd.Timestamp(now) - timedelta(hours=12), pd.Timestamp(now) + timedelta(days=7)
        for e in sorted(events, key=lambda x: x["time"]):
            if lo <= e["time"] <= hi and e["impact"] in ("High", "Medium"):
                cal.append({"time": e["time"].isoformat(), "ccy": e["ccy"], "title": e["title"], "impact": e["impact"],
                            "forecast": e["forecast"], "previous": e["previous"], "actual": e.get("actual", ""),
                            "source": e.get("actual_source") or e.get("source", "")})
    return cal


def sources(root: str) -> list:
    """Өгөгдлийн эх сурвалж бүрийн төлөв (сүүлд шинэчлэгдсэн хугацаа). ok = файл байгаа БА хэвийн хугацаандаа шинэчлэгдсэн;
    RSS-д сүүлийн татах оролдлогын бодит үр дүн (файл байгаа эсэхээр биш — 403 авсан эх сурвалж «ok» болдог байв)."""
    from . import cbank
    from . import data as dm
    cache = os.path.join(root, "cache")
    cot = sorted(glob.glob(os.path.join(cache, "cot_norm_*.parquet")), key=os.path.getmtime)
    views, newest = [], None
    try:
        with open(os.path.join(root, "views", "bank_views.json"), encoding="utf-8") as fh:
            views = json.load(fh).get("views", [])
        newest = max((v.get("published", "") for v in views), default=None)
    except (OSError, ValueError):
        pass

    def created(name):
        try:
            with open(os.path.join(root, name), encoding="utf-8") as fh:
                return json.load(fh).get("created")
        except (OSError, ValueError):
            return None
    def by_file(path, hours):
        """{ok, updated, _late}: файл байгаа ба `hours` цагаас залуу."""
        up = _mtime(path)
        late = up is not None and datetime.now(timezone.utc) - datetime.fromisoformat(up) > timedelta(hours=hours)
        return {"ok": up is not None and not late, "updated": up, "_late": late}

    try:
        with open(os.path.join(cache, "cbank_feeds.json"), encoding="utf-8") as fh:
            feeds = json.load(fh)
    except (OSError, ValueError):
        feeds = {}
    fst = feeds.get("status") or {}
    banks = {k: v for k, v in fst.items() if k not in (cbank.NEWS[0], cbank.YAHOO)}

    def by_status(name):
        v = fst.get(name) or {}
        return {"ok": bool(v.get("ok")), "updated": v.get("last_ok"), "_err": v.get("msg")}

    mt5 = dm.mt5_status()
    rows = [
        {"name": "MT5 терминал (брокерын үнэ)", "use": "Үнэ, спред, contract size", "ok": mt5["connected"],
         "detail": ("Холбогдсон" + (f" · серверийн цаг UTC{mt5['offset']:+g}" if mt5.get("offset") is not None else ""))
         if mt5["connected"] else f"Холбогдоогүй ({mt5['reason']}) — Yahoo руу шилжинэ", "updated": None},
        {"name": "Yahoo Finance", "use": "Нөөц үнийн эх сурвалж (зөвхөн судалгаа, туршилт)", "ok": True,
         "detail": "MT5 холбогдоогүй үед ашиглагдана; брокерын үнээс зөрж болно", "updated": None},
        {"name": "CFTC COT", "use": "Том тоглогчдын байршил (долоо хоног бүр)",
         "detail": "Мягмар гарагийн байршил, Баасан гарагт нийтлэгддэг (баярын үеэр огноо шилждэг)",
         **by_file(cot[-1] if cot else "", 72)},
        {"name": "ForexFactory календарь", "use": "Эдийн засгийн мэдээ, мэдээний түгжээ",
         "detail": "Энэ долоо хоногийн мэдээ", **by_file(os.path.join(cache, "ff_calendar_thisweek.json"), 24)},
        {"name": "Crypto Fear & Greed", "use": "Криптогийн сэтгэл зүй", "detail": "alternative.me",
         **by_file(os.path.join(cache, "crypto_fng.json"), 48)},
        {"name": "Банк, шинжээчийн дүгнэлт", "use": "Консенсус (гараар оруулсан)", "ok": bool(views),
         "detail": f"{len(views)} дүгнэлт · {sum(1 for v in views if v.get('verified') is not False)} нь анхны эх сурвалжаар баталгаажсан"
                   + (f" · хамгийн шинэ {newest}" if newest else ""), "updated": _mtime(os.path.join(root, "views", "bank_views.json"))},
        {"name": "Түүхэн тест (backtest)", "use": "Түүхэн магадлал, хүлээгдэх утга", "ok": created("calibration.json") is not None,
         "detail": "python -m fivers_bot backtest", "updated": created("calibration.json")},
        {"name": "Давуу тал хайх судалгаа", "use": "TP-ийн муруй, таамаглалын шалгалт", "ok": created("research_report.json") is not None,
         "detail": "python -m fivers_bot research", "updated": created("research_report.json")},
        {"name": "АНУ-ын Сангийн яам (өгөөжийн муруй)", "use": "2Y/10Y өгөөж, 2s10s — мэдээлэл (оноонд ороогүй)",
         "detail": "home.treasury.gov · FRED DGS2/DGS10-ийн анхдагч эх сурвалж, түлхүүргүй",
         **by_file(os.path.join(cache, "us_treasury.parquet"), 72)},
        {"name": "CBOE VIX", "use": "Эрсдэлийн хандлага — мэдээлэл (оноонд ороогүй)",
         "detail": "cdn.cboe.com · 1990 оноос", **by_file(os.path.join(cache, "vix.parquet"), 72)},
        {"name": "CBOE GVZ (алтны опционы хэлбэлзэл)", "use": "Алтны опционы далд хэлбэлзэл — мэдээлэл (оноонд ороогүй)",
         "detail": "cdn.cboe.com · GLD опционоос, 2009 оноос", **by_file(os.path.join(cache, "gvz.parquet"), 72)},
        {"name": "АНУ-ын бодит хүү (TIPS 10Y)", "use": "Алтны гол хүчин зүйл — мэдээлэл (оноонд ороогүй)",
         "detail": "home.treasury.gov · бодит өгөөжийн муруй, түлхүүргүй",
         **by_file(os.path.join(cache, "us_real_yield.parquet"), 72)},
        {"name": "Төв банкны RSS (Fed, ECB, BoE, BoJ)", "use": "FOMC мэдэгдлийн ялгаа, hawk-dove оноо — мэдээлэл",
         "ok": bool(banks) and all(v.get("ok") for v in banks.values()), "detail": "Албан ёсны RSS · python -m fivers_bot cbank",
         "updated": max((v.get("last_ok") or "" for v in banks.values()), default="") or None,
         "_err": ", ".join(k for k, v in banks.items() if not v.get("ok"))},
        {"name": "FXStreet RSS", "use": "Мэдээний гарчиг (зөвхөн гарчиг + холбоос)", "detail": "fxstreet.com/rss/news",
         **by_status(cbank.NEWS[0])},
        {"name": "Yahoo Finance мэдээ", "use": "Мэдээний гарчиг (зөвхөн гарчиг + холбоос)",
         "detail": "Хайлт: " + ", ".join(cbank.YAHOO_QUERIES), **by_status(cbank.YAHOO)},
    ]
    for r in rows:
        late, err = r.pop("_late", False), r.pop("_err", None)
        if late:
            r["detail"] += " · ХУУЧИРСАН — сүүлийн үед шинэчлэгдсэнгүй"
        if err:
            r["detail"] += f" · татагдсангүй: {err}"
    return rows


# Самбараас өөрчилж болох тохиргоо: (хэсэг, түлхүүр) → (доод, дээд) эсвэл зөвшөөрөгдсөн утгууд
EDITABLE = {
    ("account", "balance"): (100, 1e8), ("account", "prev_day_balance"): (0, 1e8), ("account", "prev_day_equity"): (0, 1e8),
    ("risk", "max_total_open_risk_pct"): (0.1, 10), ("risk", "max_share_of_daily_limit"): (0.05, 1),
    ("selection", "ideas"): (1, 12), ("selection", "min_score"): (0, 100), ("selection", "max_pair_correlation"): (0.3, 1),
    ("technical", "price_source"): ("auto", "mt5", "yahoo"),
}
NULLABLE = {("account", "prev_day_balance"), ("account", "prev_day_equity")}
GRADES = ("A", "B", "C")


def settings_get(root: str) -> dict:
    with open(os.path.join(root, "config.json"), encoding="utf-8") as fh:
        cfg = json.load(fh)
    out = {f"{a}.{b}": cfg.get(a, {}).get(b) for a, b in EDITABLE}
    for g in GRADES:
        out[f"risk.risk_pct_by_grade.{g}"] = cfg["risk"]["risk_pct_by_grade"].get(g)
    acc = cfg["account"]
    out["_readonly"] = {"program": acc.get("program"), "profit_target_pct": acc.get("profit_target_pct"),
                        "daily_loss_limit_pct": acc.get("daily_loss_limit_pct"), "max_loss_pct": acc.get("max_loss_pct"),
                        "rules_verified": acc.get("rules_verified"), "instruments": len(cfg["instruments"]),
                        "excluded": [i["symbol"] for i in cfg.get("excluded_instruments", [])],
                        "max_cost_r": cfg.get("costs", {}).get("max_cost_r", 0.15),
                        "contracts_verified": sum(1 for i in cfg["instruments"] if i["type"] == "forex" or i.get("contract_verified"))}
    return out


def settings_set(root: str, changes: Dict[str, object]) -> dict:
    """Зөвхөн EDITABLE-д байгаа түлхүүрийг хязгаарын дотор өөрчилнө. Буруу утгад ValueError."""
    path = os.path.join(root, "config.json")
    with open(path, encoding="utf-8") as fh:
        cfg = json.load(fh)
    for k, v in changes.items():
        parts = k.split(".")
        if len(parts) == 3 and parts[:2] == ["risk", "risk_pct_by_grade"] and parts[2] in GRADES:
            x = float(v)
            if not 0 <= x <= 2:
                raise ValueError(f"{k}: 0–2 хооронд байх ёстой")
            cfg["risk"]["risk_pct_by_grade"][parts[2]] = x
            continue
        key = tuple(parts)
        if key not in EDITABLE:
            raise ValueError(f"{k}: өөрчлөх боломжгүй тохиргоо")
        rule = EDITABLE[key]
        if isinstance(rule[0], str):
            if v not in rule:
                raise ValueError(f"{k}: {', '.join(rule)} байх ёстой")
            cfg[key[0]][key[1]] = v
        elif v in (None, "") and key in NULLABLE:
            cfg[key[0]][key[1]] = None
        else:
            x = float(v)
            if x != x or not rule[0] <= x <= rule[1]:
                raise ValueError(f"{k}: {rule[0]:g}–{rule[1]:g} хооронд байх ёстой")
            cfg[key[0]][key[1]] = int(x) if key == ("selection", "ideas") else x
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(cfg, fh, ensure_ascii=False, indent=2)
    os.replace(tmp, path)
    return settings_get(root)


# ---------------------------------------------------------------- /api/macro (Phase 4)
MACRO_PAIRS = ("EURUSD", "GBPUSD", "USDJPY", "AUDUSD", "NZDUSD", "USDCAD", "USDCHF", "EURGBP", "EURJPY")
_MACRO_CACHE = {"t": 0.0, "data": None}
MACRO_TTL = 600


def _iso(v):
    if v is None or pd.isna(v):
        return None
    try:
        return pd.Timestamp(v).isoformat()
    except Exception:  # noqa: BLE001
        return str(v)


def _num(v):
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return None if f != f else round(f, 4)


def macro_payload(root: str, force: bool = False) -> dict:
    """Самбарын макро хэсэг: валютын эдийн засгийн сюрпризийн индекс (ESI), сүүлийн сюрпризүүд, 2 жилийн хүүний
    зөрүү, АНУ-ын бодит хүү/VIX горим, мэдээний сентимент ба гарчгууд (эх холбоостой), эх сурвалжийн төлөв.
    Бүгд МЭДЭЭЛЭЛ — оноонд ороогүй. 10 минут санах ойд хадгална."""
    import time as _t
    from . import econcal, macro, nlp_news, surprise
    if not force and _MACRO_CACHE["data"] is not None and _t.time() - _MACRO_CACHE["t"] < MACRO_TTL:
        return _MACRO_CACHE["data"]
    now = pd.Timestamp.now(tz="UTC")
    cache = os.path.join(root, "cache")
    out = {"time": now.isoformat(), "informational": True, "health": {}}
    # ---- эдийн засгийн сюрприз
    try:
        arch = econcal.load_archive(cache)
        sc = surprise.score(arch)
        out["surprise_index"] = surprise.esi_table(sc, now)
        rec = sc[(sc["time_utc"] < now) & (sc["time_utc"] >= now - pd.Timedelta(days=7))].sort_values("time_utc", ascending=False).head(15)
        out["surprise_recent"] = [{"time": _iso(r.time_utc), "ccy": r.ccy, "title": r.title, "actual": _num(r.a),
                                   "forecast": _num(r.f), "z": _num(r.z), "approx": bool(r.approx)} for r in rec.itertuples(index=False)]
        last_act = arch[arch["actual"].fillna("") != ""]["time_utc"].max() if len(arch) else None
        out["health"]["calendar"] = {"ok": bool(len(arch)), "archive_rows": int(len(arch)), "tier1_scored": int(len(sc)),
                                     "has_actual": bool(last_act is not None and pd.Timestamp(last_act) >= now - pd.Timedelta(hours=72)),
                                     "last_actual": _iso(last_act),
                                     "mt5_history": os.path.exists(econcal.HIST_FILE)}
    except Exception as e:  # noqa: BLE001
        out["surprise_index"], out["surprise_recent"] = {}, []
        out["health"]["calendar"] = {"ok": False, "error": safe(e)}
    # ---- хүү, VIX
    try:
        mx, mmeta = macro.macro_series(root)
        pol = macro.policy_rates(root)
        out["us_rates"] = macro.us_rates_now(mx, now)
        out["y2_spreads"] = {p: macro.y2_spread(mx, p, now, pol) for p in MACRO_PAIRS}
        last = {c: _iso(mx[c].dropna().index.max()) for c in mx.columns} if mx is not None else {}
        gone = mmeta.get("missing") or []
        out["health"]["fred"] = {"ok": mx is not None and not gone and not mmeta.get("stale"), "missing": gone,
                                 "sources": mmeta.get("sources", {}), "warnings": mmeta.get("warnings", []),
                                 "last": last, "key": bool(os.environ.get("FRED_API_KEY", "").strip())}
    except Exception as e:  # noqa: BLE001
        out["us_rates"], out["y2_spreads"] = {}, {}
        out["health"]["fred"] = {"ok": False, "error": safe(e)}
    out["fedwatch"] = macro.fedwatch()
    # ---- мэдээний сентимент
    try:
        ndf, nmeta = nlp_news.refresh(root)
        out["news_sentiment"] = nlp_news.aggregate(ndf, now)
        out["headlines"] = nlp_news.top_headlines(ndf, now)
        out["health"]["news_nlp"] = nlp_news.health(ndf, nmeta, now)
    except Exception as e:  # noqa: BLE001
        out["news_sentiment"], out["headlines"] = {}, []
        out["health"]["news_nlp"] = {"ok": False, "error": safe(e)}
    _MACRO_CACHE.update(t=_t.time(), data=out)
    return out
