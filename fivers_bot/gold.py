"""Алтны (XAUUSD) тусгай тойм — санаа гаргах бүрт тайланд орно.

Бусад санаанаас ялгаатай нь банкны судалгааны (макро) ба брокерын (техник) хоёр өнцгийг нэгтгэнэ:
  * Техник: D1/H4 чиг, RSI, ATR, ойрын дэмжлэг/эсэргүүцэл (fractal swing), 1/5/20 өдрийн өөрчлөлт.
  * Макро хүчин зүйлс: АНУ-ын бодит хүү (TIPS 10Y), долларын индекс, 2 жилийн хүү, VIX, алтны опционы
    хэлбэлзэл (GVZ). Чиглэл нь алтны уламжлалт хамаарлаар (бодит хүү/доллар өсөх = алтанд дарамт).
  * Банкны зорилтууд: views/bank_views.json дахь XAUUSD-ийн тоон зорилтын медиан (хоцрогдолтой байж болно).
  * Хувилбарууд (өсөх / суурь / буурах) ба нөхцөлт төлөвлөгөө (түвшин дээр хүлээх).

Бүгд МЭДЭЭЛЭЛ: макро ба банкны зорилт research-ээр батлагдаагүй тул оноо, лот, EV-д нөлөөлөхгүй.
Нөхцөлт төлөвлөгөө нь ботын түүхэн тестээр шалгагдаагүй — лот 0.
"""
from __future__ import annotations

import statistics
from datetime import datetime, timedelta, date
from typing import Optional

import pandas as pd

from . import chart as ch
from .consensus import latest_only
from .indicators import enrich

SYMBOL = "XAUUSD"
TARGET_MAX_AGE_DAYS = 120


def _r(x: Optional[float], d: int = 2) -> Optional[float]:
    return None if x is None or pd.isna(x) else round(float(x), d) + 0.0


def _px(x: float) -> str:
    return f"{x:,.0f}" if x >= 1000 else f"{x:,.2f}"


def _levels(D: pd.DataFrame, H: pd.DataFrame, live: float, atr: float) -> dict:
    """Ойрын 2 дэмжлэг ба 2 эсэргүүцэл: D1 swing (k=2, 120 лаа) + H4 swing (k=3, 180 лаа ≈ 30 хоног).
    Үнээс 0.25 ATR-аас ойрхон түвшнийг алгасаж, хоорондоо 0.3 ATR-аас ойр түвшнийг нэгтгэнэ."""
    tail = D.iloc[-120:]
    hd, ld = ch.pivots(tail, 2)
    hh, lh = ch.pivots(H.iloc[-180:], 3)
    gap = 0.25 * atr
    sup = sorted({p for _, p in ld + lh if p < live - gap}, reverse=True)
    res = sorted({p for _, p in hd + hh if p > live + gap})
    lo20, hi20 = float(tail.Low.iloc[-20:].min()), float(tail.High.iloc[-20:].max())

    def thin(xs):
        out = []
        for x in xs:
            if all(abs(x - y) >= 0.3 * atr for y in out):
                out.append(x)
        return out[:2]
    sup, res = thin(sup), thin(res)
    if not sup and lo20 < live:
        sup = [lo20]
    if not res and hi20 > live:
        res = [hi20]
    return {"support": [_r(x) for x in sup], "resistance": [_r(x) for x in res], "low20": _r(lo20), "high20": _r(hi20)}


def _driver(name: str, value, effect: int, text: str, unit: str = "") -> dict:
    return {"name": name, "value": value, "unit": unit, "effect": effect, "text": text}


def macro_drivers(us_now: Optional[dict], cx_now: Optional[dict]) -> list:
    """Алтанд нөлөөлдөг макро хүчин зүйлс. effect: +1 = алтыг дэмжинэ, −1 = дарамт, 0 = холимог/эрсдэлийн дохио."""
    us, cx, out = us_now or {}, cx_now or {}, []
    ry, ryc = cx.get("ry10"), cx.get("ry10_chg")
    if ryc is not None:
        e = -1 if ryc > 5 else 1 if ryc < -5 else 0
        out.append(_driver("Бодит хүү (TIPS 10Y)", f"{ry:.2f}% · 20 хоног {ryc:+.0f}bp" if ry is not None else f"{ryc:+.0f}bp", e,
                           "Бодит хүү өсөхөд алтыг (хүүгүй хөрөнгө) эзэмших өртөг нэмэгддэг — ихэвчлэн дарамт." if e < 0 else
                           "Бодит хүү буурч байна — алтыг эзэмших өртөг багасч, ихэвчлэн дэмжлэг." if e > 0 else
                           "Бодит хүү бараг өөрчлөгдөөгүй — төвийг сахисан."))
    dm = us.get("dxy_mom")
    if dm is not None:
        e = -1 if dm > 0.5 else 1 if dm < -0.5 else 0
        out.append(_driver("Долларын индекс (20 хоног)", f"{dm:+.2f}%", e,
                           "Доллар бэхжиж байна — алт доллараар үнэлэгддэг тул ихэвчлэн дарамт." if e < 0 else
                           "Доллар суларч байна — ихэвчлэн алтанд дэмжлэг." if e > 0 else "Доллар тогтвортой."))
    y2c = us.get("y2_chg")
    if y2c is not None:
        e = -1 if y2c > 10 else 1 if y2c < -10 else 0
        out.append(_driver("АНУ-ын 2 жилийн хүү (20 хоног)", f"{us.get('y2', 0):.2f}% · {y2c:+.0f}bp", e,
                           "Зах зээл Fed-ийг илүү хатуу гэж үнэлж байна — алтанд сөрөг." if e < 0 else
                           "Зах зээл Fed-ийн хүү бууралтыг үнэлж байна — алтанд эерэг." if e > 0 else
                           "Fed-ийн хүлээлт төдийлөн өөрчлөгдөөгүй."))
    vix, vc = us.get("vix"), us.get("vix_chg")
    if vix is not None:
        hi = vix >= 25 or (vc or 0) >= 3
        out.append(_driver("VIX (хувьцааны айдас)", f"{vix:.1f}" + (f" · {vc:+.1f}" if vc is not None else ""), 0,
                           "Айдас өссөн: хоргодох эрэлт алтыг дэмжиж болох ч огцом уналтын үед хөрөнгө оруулагчид "
                           "алтаа зарж бэлэн мөнгө босгодог — нөлөө холимог." if hi else "Айдас дунд зэрэг — алтанд онцгой нөлөөгүй."))
    g, gc = cx.get("gvz"), cx.get("gvz_chg")
    if g is not None:
        out.append(_driver("Алтны опционы хэлбэлзэл (GVZ)", f"{g:.1f}" + (f" · 20 хоног {gc:+.1f}" if gc is not None else ""), 0,
                           "Өндөр: алтны хүлээгдэж буй хэлбэлзэл их — SL-ийг ATR-аар өргөн, лотыг бага байлгана." if g >= 22 else
                           "Хэвийн түвшин."))
    return out


def bank_targets(views: list, live: float, today: date) -> Optional[dict]:
    """views/bank_views.json-ийн XAUUSD-ийн тоон зорилтууд (сүүлийн 120 хоног) ба шинжээчдийн чиглэл."""
    rows, bias = [], {"bullish": 0, "bearish": 0, "neutral": 0}
    for v in latest_only([v for v in views or [] if v.get("instrument") == SYMBOL]):   # банк зорилтоо шинэчилбэл хуучныг тоолохгүй
        try:
            pub = datetime.strptime(str(v.get("published", ""))[:10], "%Y-%m-%d").date()
        except ValueError:
            continue
        if (today - pub).days > TARGET_MAX_AGE_DAYS:
            continue
        if v.get("target") is not None:
            rows.append({"source": v.get("source", "?"), "published": pub.isoformat(), "target": float(v["target"]),
                         "horizon": v.get("horizon", ""), "verified": v.get("verified") is not False})
        elif v.get("bias") in bias:
            bias[v["bias"]] += 1
    if not rows and not any(bias.values()):
        return None
    rows.sort(key=lambda x: x["published"], reverse=True)
    med = statistics.median(r["target"] for r in rows) if rows else None
    return {"targets": rows[:8], "median": _r(med), "n": len(rows),
            "vs_price_pct": _r(100 * (med / live - 1), 1) if med else None, "analyst_bias": bias}


def _plan(bias: int, live: float, atr: float, lv: dict, digits: int = 2, min_rr: float = 1.5, max_rr: float = 3.5) -> list:
    """Түвшин дээр хүлээх нөхцөлт төлөвлөгөө. SL = түвшнээс 0.6 D1 ATR цааш.
    TP1 = R:R 1.5–3.5 өгөх эсрэг талын эхний түвшин; тийм түвшин алга бол 2R (тэмдэглэнэ)."""
    ups = sorted({x for x in lv["resistance"] + [lv.get("high20")] if x and x > live})
    dns = sorted({x for x in lv["support"] + [lv.get("low20")] if x and x < live}, reverse=True)
    out = []

    def mk(side, lvl, others):
        sg = 1 if side == "BUY" else -1
        entry = lvl + sg * 0.15 * atr
        stop = lvl - sg * 0.6 * atr
        risk = abs(entry - stop)
        tp = next((x for x in others if min_rr * risk <= (x - entry) * sg <= max_rr * risk), None)
        note = ""
        if tp is None:
            far = any((x - entry) * sg > max_rr * risk for x in others)
            tp = entry + sg * 2 * risk
            note = " TP1 = 2R (эсрэг талын түвшин хэт хол)." if far else " TP1 = 2R (эсрэг талын түвшин хэт ойр)."
        what = "дэмжлэг рүү буцаж ирвэл худалдан авах" if sg > 0 else "эсэргүүцэл рүү өгсвөл зарах"
        out.append({"side": side, "entry": round(entry, digits), "stop": round(stop, digits), "tp1": round(tp, digits),
                    "rr": round(abs(tp - entry) / risk, 2), "level": round(lvl, digits),
                    "why": f"{_px(lvl)} {what} (LIMIT); SL түвшнээс 0.6 ATR цааш.{note}"})
    if dns and bias >= 0:
        mk("BUY", dns[0], ups)
    if ups and bias <= 0:
        mk("SELL", ups[0], dns)
    return out


def brief(d1: pd.DataFrame, h4: pd.DataFrame, live: float, now: datetime, idea=None, us_now=None, cx_now=None,
          views=None, calendar=None, chosen: bool = False) -> dict:
    D, H = enrich(d1), enrich(h4)
    d, h = D.iloc[-1], H.iloc[-1]
    atr = float(d.atr)
    t_d1 = 1 if d.Close > d.ema50 > d.ema200 else -1 if d.Close < d.ema50 < d.ema200 else 0
    t_h4 = 1 if h.ema20 > h.ema50 else -1
    close = D.Close

    def chg(n):
        return _r(100 * (live / float(close.iloc[-1 - n]) - 1), 2) if len(close) > n else None
    lv = _levels(D, H, live, atr)
    drivers = macro_drivers(us_now, cx_now)
    tilt = sum(x["effect"] for x in drivers)
    banks = bank_targets(views, live, now.date())
    tech = t_d1 if t_d1 else 0
    rsi = float(d.rsi)

    events = []
    for e in calendar or []:
        try:
            t = datetime.fromisoformat(str(e.get("time")))
        except ValueError:
            continue
        if e.get("ccy") == "USD" and e.get("impact") == "High" and now <= t <= now + timedelta(days=7):
            events.append({"time": t.isoformat(), "title": e.get("title", "")})
    bias = tech if tech else (1 if tilt > 0 else -1 if tilt < 0 else 0)
    # ---- Тойм өгүүлбэр
    tech_txt = {1: "D1 өсөх чиг (үнэ EMA50 > EMA200-ээс дээш)", -1: "D1 буурах чиг (үнэ EMA50 < EMA200-аас доош)",
                0: "D1 чиг тодорхойгүй (EMA-ууд холилдсон)"}[t_d1]
    macro_lbl = "алтыг дэмжиж байна" if tilt > 0 else "алтанд дарамт үзүүлж байна" if tilt < 0 else "холимог"
    if tech and tilt:
        agree = "Техник ба макро нийцэж байна" if (tech > 0) == (tilt > 0) else "Техник ба макро зөрчилдөж байна — болгоомжтой"
    else:
        agree = "Нэг тал нь тодорхойгүй — чиглэлийн итгэл сул"
    s1 = lv["support"][0] if lv["support"] else None
    r1 = lv["resistance"][0] if lv["resistance"] else None
    head = (f"Алт ${_px(live)}: {tech_txt}; макро хүчин зүйлс {macro_lbl}. {agree}."
            + (f" Гол түвшин: {_px(s1)} (дэмжлэг)" if s1 else "") + (f" / {_px(r1)} (эсэргүүцэл)." if r1 else "."))
    soon = [e for e in events if datetime.fromisoformat(e["time"]) <= now + timedelta(hours=24)]
    if soon:
        t0 = datetime.fromisoformat(soon[0]["time"])
        head += (f" Анхаар: {t0:%m-%d %H:%M} UTC-д АНУ-ын {', '.join(dict.fromkeys(e['title'] for e in soon[:4]))} — "
                 "мэдээний үеэр алтны хэлбэлзэл огцом өсдөг.")

    explain = [
        f"Техник: {tech_txt}, H4 {'өсөх' if t_h4 > 0 else 'буурах'} талд. RSI(D1) {rsi:.0f}"
        + (" — хэт худалдан авалт." if rsi >= 70 else " — хэт борлуулалт." if rsi <= 30 else ".")
        + f" Өдрийн дундаж хэлбэлзэл (ATR) ${_px(atr)} буюу {100 * atr / live:.1f}%.",
        "Макро: " + "; ".join(f"{x['name']} {x['value']}" for x in drivers if x["effect"]) + "." if any(x["effect"] for x in drivers)
        else "Макро: бодит хүү, доллар, 2 жилийн хүүний 20 хоногийн өөрчлөлт бага — тодорхой түлхэц алга.",
    ]
    if banks and banks.get("median"):
        explain.append(f"Банкны зорилт: {banks['n']} зорилтын медиан ${_px(banks['median'])} — одоогийн үнээс "
                       f"{banks['vs_price_pct']:+.1f}%. Эдгээр нь ихэвчлэн улирал/жилийн төгсгөлийн зорилт бөгөөд богино "
                       "хугацааны чиглэлийг заадаггүй, хоцрогдолтой байж болно.")
    if idea is not None:
        ev = idea.expected_r
        explain.append(f"Ботын санаа: {idea.side} {idea.setup} ({idea.order_type}) {_px(idea.entry)}, SL {_px(idea.stop)}, "
                       f"TP1 {_px(idea.tp1)} — EV {'—' if ev is None else f'{ev:+.2f}R'}"
                       + ("; нотолгоо сул тул лот 0." if idea.evidence == "LOW" or not idea.lots else "."))
        isg = 1 if idea.side == "BUY" else -1
        against = [n for n, v in (("D1 чиг", tech), ("макро хүчин зүйлс", tilt)) if v and (v > 0) != (isg > 0)]
        if against:
            explain.append(f"Анхаар: ботын {idea.side} санаа {' ба '.join(against)}-ийн эсрэг чиглэлд — "
                           "чиг хандлагын эсрэг санаа тул эрсдэл өндөр, болгоомжтой.")
    else:
        explain.append("Ботын техник сетап одоогоор алтанд үүсээгүй — доорх нөхцөлт төлөвлөгөөг түвшин дээр хүлээнэ.")

    # ---- Хувилбарууд
    scen = []
    if r1:
        r2 = lv["resistance"][1] if len(lv["resistance"]) > 1 else r1 + atr
        scen.append({"name": "Өсөх", "trigger": f"D1 хаалт {_px(r1)}-ээс дээш", "target": _r(r2),
                     "drivers": "бодит хүү ба доллар буурах, Fed-ийн хүү бууралтын хүлээлт, геополитикийн эрсдэл"})
    if s1 and r1:
        scen.append({"name": "Суурь (хажуу)", "trigger": f"{_px(s1)} – {_px(r1)} хооронд", "target": None,
                     "drivers": "макро дохио холимог үед түвшний хооронд хэлбэлзэнэ"})
    if s1:
        s2 = lv["support"][1] if len(lv["support"]) > 1 else s1 - atr
        scen.append({"name": "Буурах", "trigger": f"D1 хаалт {_px(s1)}-ээс доош", "target": _r(s2),
                     "drivers": "бодит хүү ба доллар өсөх, Fed хатуу байр суурь, ETF-ээс гарах урсгал"})

    return {
        "symbol": SYMBOL, "price": _r(live), "chg_1d": chg(1), "chg_5d": chg(5), "chg_20d": chg(20),
        "atr_d1": _r(atr), "atr_pct": _r(100 * atr / live, 2), "rsi_d1": _r(rsi, 0),
        "trend_d1": t_d1, "trend_h4": t_h4, "ema50": _r(d.ema50), "ema200": _r(d.ema200), "levels": lv,
        "drivers": drivers, "macro_tilt": tilt, "banks": banks,
        "headline": head, "explain": explain, "scenarios": scen, "plan": _plan(bias, live, atr, lv),
        "events": events[:6],
        "idea": None if idea is None else {k: getattr(idea, k) for k in (
            "side", "setup", "order_type", "entry", "stop", "tp1", "tp2", "rr", "score", "grade", "expected_r",
            "evidence", "lots")} | {"chosen": chosen},
        "note": "Макро хүчин зүйлс, банкны зорилт ба нөхцөлт төлөвлөгөө нь мэдээлэл — түүхэн тестээр батлагдаагүй тул "
                "оноо, лот, EV-д нөлөөлөхгүй. Санхүүгийн зөвлөгөө биш.",
    }


def print_brief(g: dict) -> None:
    print("\n=== Алтны тойм (XAUUSD) ===")
    print(g["headline"])
    for x in g["explain"]:
        print("  •", x)
    for p in g["plan"]:
        print(f"  Нөхцөлт: {p['side']} {p['entry']} · SL {p['stop']} · TP1 {p['tp1']} (R:R {p['rr']}) — {p['why']}")
    print("  " + g["note"])
