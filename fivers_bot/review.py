"""Өмнө гаргасан санаануудын үр дүнг бодит үнээр шалгах — forward test (түүхэн тестээс гадуурх бодит нотолгоо).

* Тайланд гарсан БҮХ санааг шалгана: лоттой (бодит) болон EV шүүлтүүрээр лот 0 болсон «зөвхөн ажиглах» (paper).
  Өмнө нь зөвхөн лоттой санааг шалгадаг байсан тул EV шүүлтүүр асаалттай үед бот өөрийн санааг огт хэмжиж чаддаггүй байв.
* Давхардал: тухайн символ+чиглэлд өмнөх тайлангийн санаа хүлээгдэж/нээлттэй байх хугацаанд гарсан дараагийн
  тайлангуудын ижил санааг (цаг тутмын давтан ажиллагаа) нэг л удаа тоолно — эс бөгөөс статистик хэт өөдрөг/гутранги болно.
* «Шөнө барихгүй» профайл (hold_nights = 0): биелснээс хойшх Нью-Йоркийн 17:00 (своп) хүрэхээс өмнөх сүүлийн H1 лааны
  хаалтаар хаана — research-ийн «t2_n0» сегменттэй ижил дүрэм (өмнө нь 5 хоног хүртэл барьж шалгадаг байв).
"""
import glob
import json
import math
import os
from typing import Dict, List, Optional

import pandas as pd

from . import costs as cm
from .data import DataError, fetch_h1_since

EXPIRY_HOURS = 120  # 5 хоног
NY = "America/New_York"
RESOLVED = ("WIN", "LOSS", "TIME")
MIN_CI = 30                         # үүнээс цөөн хаагдсан санаанд итгэлийн завсар, дүгнэлт гаргахгүй
FINAL = RESOLVED + ("EXPIRED",)     # дахин өөрчлөгдөхгүй үр дүн → кэшлэнэ (дараагийн шалгалтад үнэ дахин татахгүй)
REVIEW_VERSION = 2                  # simulate/apply_cost/давхардлын дүрэм өөрчлөгдвөл нэмэгдүүлнэ → хуучин кэш хүчингүй
CACHE_FILE = "review_cache.json"    # cache/ доторх: хаагдсан санааны үр дүн
SUMMARY_FILE = "forward_test.json"  # cache/ доторх: сүүлийн forward-test тойм (самбарын «Тойм» карт)
LEDGER = os.path.join("deploy", "published", "ledger.jsonl")     # нийтэлсэн тайлан бүр нэг мөр (tools/publish_local.py нэмнэ)
PUBLISHED_FILE = "published_test.json"                           # cache/ доторх: нийтэлсэн санааны дүн (нийтийн самбарт ч гарна)


def intraday(idea: dict) -> bool:
    """Шөнө барихгүй (NY 17:00-ээс өмнө хаах) профайлын санаа эсэх."""
    return idea.get("hold_nights") == 0 or str(idea.get("hold_plan") or "").startswith("Шөнө барихгүй")


def ny_cutoff(ts) -> pd.Timestamp:
    """ts-ээс хойших хамгийн ойрын Нью-Йоркийн 17:00 (своп бодогдох, 5ers серверийн өдөр солигдох цаг), UTC-ээр."""
    t = pd.Timestamp(ts)
    t = t.tz_localize("UTC") if t.tzinfo is None else t.tz_convert("UTC")
    ny = t.tz_convert(NY)
    day = pd.Timestamp(ny.date())
    cut = (day + pd.Timedelta(hours=17)).tz_localize(NY)
    if ny >= cut:
        cut = (day + pd.Timedelta(days=1, hours=17)).tz_localize(NY)
    return cut.tz_convert("UTC")


def simulate(idea: dict, h1: pd.DataFrame) -> dict:
    if h1 is None or h1.empty:
        return {"status": "NO_DATA", "r": 0.0}
    side = 1 if idea["side"] == "BUY" else -1
    e, sl, tp = idea["entry"], idea["stop"], idea["tp1"]
    filled = idea["order_type"] == "MARKET"
    start = h1.index[0] if len(h1) else None
    fill_ts = start if filled else None
    res = _simulate(idea, h1, side, e, sl, tp, filled, start, fill_ts)
    res.setdefault("filled_at", None)
    return res


def _simulate(idea, h1, side, e, sl, tp, filled, start, fill_ts) -> dict:
    risk = abs(e - sl)
    cap = intraday(idea)
    cutoff = ny_cutoff(fill_ts) if (filled and cap) else None
    hour = pd.Timedelta(hours=1)

    def done(status, r, ts):
        return {"status": status, "r": r, "closed_at": str(ts), "filled_at": str(fill_ts)}

    def time_exit(ts, close):
        return done("TIME", round(side * (close - e) / risk, 2), ts)

    for ts, bar in h1.iterrows():
        if start is not None and (ts - start).total_seconds() / 3600 > EXPIRY_HOURS and not filled:
            return {"status": "EXPIRED", "r": 0.0}
        if not filled:
            if (side == 1 and bar.Low <= e) or (side == -1 and bar.High >= e):
                filled, fill_ts = True, ts
                cutoff = ny_cutoff(ts) if cap else None
                # LIMIT биелсэн лааны дээд/доод үнэ биелэхээс өмнө гарсан байж болно → TP-г зөвхөн хаалтаар шалгана
                if (bar.Low <= sl) if side == 1 else (bar.High >= sl):
                    return done("LOSS", -1.0, ts)
                if (bar.Close >= tp) if side == 1 else (bar.Close <= tp):
                    return done("WIN", round(abs(tp - e) / risk, 2), ts)
                if cutoff is not None and ts + hour >= cutoff:
                    return time_exit(ts, bar.Close)
            continue
        if cutoff is not None and ts >= cutoff:           # энэ лаа своп-оос хойш эхэлсэн → өмнөх лааны хаалтаар хаасан
            prev = h1.Close[h1.index < ts]
            return time_exit(prev.index[-1], float(prev.iloc[-1])) if len(prev) else time_exit(ts, bar.Open)
        hit_sl = bar.Low <= sl if side == 1 else bar.High >= sl
        hit_tp = bar.High >= tp if side == 1 else bar.Low <= tp
        if hit_sl:  # нэг лаанд хоёулаа бол консерватив — SL гэж үзнэ
            return done("LOSS", -1.0, ts)
        if hit_tp:
            return done("WIN", round(abs(tp - e) / risk, 2), ts)
        if cutoff is not None and ts + hour >= cutoff:
            return time_exit(ts, bar.Close)
    if not filled:
        if start is not None and (h1.index[-1] - start).total_seconds() / 3600 > EXPIRY_HOURS:
            return {"status": "EXPIRED", "r": 0.0}
        return {"status": "PENDING", "r": 0.0}
    last = float(h1.Close.iloc[-1])
    return {"status": "OPEN", "r": round(side * (last - e) / risk, 2), "filled_at": str(fill_ts),
            "closed_at": str(h1.index[-1])}


def apply_cost(res: dict, idea: dict, inst: dict) -> dict:
    """Биелсэн арилжааны R-ээс бодит зардлыг (спред, MARKET гулсалт, шимтгэл, своп — Лхагва ×3) хасна.
    r = зардлын дараах, r_gross = зардлын өмнөх."""
    if res.get("status") not in RESOLVED + ("OPEN",) or not res.get("filled_at") or res.get("filled_at") == "None":
        return res
    t0, t1 = pd.Timestamp(res["filled_at"]), pd.Timestamp(res["closed_at"])
    hold = max(0, int((t1 - t0).total_seconds() // 3600))
    c = cm.trade_cost_r(inst or {}, idea["side"], idea["order_type"], abs(idea["entry"] - idea["stop"]), hold, t0,
                        entry=idea["entry"])
    return {**res, "r_gross": res["r"], "cost_r": round(c["cost_r"], 3), "r": round(res["r"] - c["cost_r"], 3)}


def _end_time(res: dict, created: pd.Timestamp) -> Optional[pd.Timestamp]:
    """Энэ санаа (хүлээгдэх эсвэл нээлттэй) идэвхтэй байх хугацааны төгсгөл. None = одоо ч идэвхтэй."""
    st = res.get("status")
    if st in RESOLVED and res.get("closed_at"):
        return pd.Timestamp(res["closed_at"])
    if st == "EXPIRED":
        return created + pd.Timedelta(hours=EXPIRY_HOURS)
    if st in ("NO_DATA",) or str(st).startswith("ERROR"):
        return created
    return None                                            # PENDING / OPEN


def _row_key(file: str, symbol: str, side: str) -> str:
    return f"{file}|{symbol}|{side}"


def _cache_load(path: Optional[str]) -> Dict[str, dict]:
    """Хаагдсан санааны өмнөх үр дүн {түлхүүр: мөр}. Хувилбар зөрвөл (дүрэм өөрчлөгдсөн) хоосон."""
    if not path:
        return {}
    try:
        with open(path, encoding="utf-8") as fh:
            c = json.load(fh)
    except (OSError, ValueError):
        return {}
    rows = c.get("rows") if isinstance(c, dict) and c.get("version") == REVIEW_VERSION else None
    return rows if isinstance(rows, dict) else {}


def _atomic_json(path: str, obj) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = f"{path}.{os.getpid()}.tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, ensure_ascii=False)
    os.replace(tmp, path)


def _cache_save(path: Optional[str], rows: List[dict]) -> None:
    if not path:
        return
    keep = {_row_key(r["file"], r["symbol"], r["side"]): r for r in rows if r.get("status") in FINAL}
    try:
        _atomic_json(path, {"version": REVIEW_VERSION, "rows": keep})
    except OSError:
        pass


def _instruments(root: str) -> Dict[str, dict]:
    try:
        with open(os.path.join(root, "config.json"), encoding="utf-8") as fh:
            cfg = json.load(fh)
        return {i["symbol"]: i for i in cfg["instruments"] + cfg.get("excluded_instruments", [])}
    except (OSError, ValueError, KeyError):
        return {}


def _read_reports(report_dir: str):
    for f in sorted(glob.glob(os.path.join(report_dir, "ideas_*.json"))):
        try:
            with open(f, encoding="utf-8") as fh:
                yield os.path.basename(f), json.load(fh)
        except (OSError, ValueError):
            continue


def _read_ledger(path: str) -> list:
    """[(тайлангийн нэр, тайлан)] гарсан цагийн дарааллаар — бүртгэлийн дутуу бичигдсэн мөрийг алгасна."""
    out = []
    try:
        with open(path, encoding="utf-8", errors="replace") as fh:
            lines = fh.read().splitlines()
    except OSError:
        return out
    for line in lines:
        try:
            x = json.loads(line)
        except ValueError:
            continue
        if isinstance(x, dict) and x.get("created_utc") and isinstance(x.get("ideas"), list):
            out.append((str(x.get("report")), x))
    return sorted(out, key=lambda p: p[1]["created_utc"])


def review_all(report_dir: str, fetch=None, cache_path: Optional[str] = None) -> List[dict]:
    """Бүх бодит тайлангийн санааг (лоттой + зөвхөн ажиглах) цаг хугацааны дарааллаар шалгана. fetch — тестэд.
    cache_path — өгвөл хаагдсан (WIN/LOSS/TIME/EXPIRED) санааг дахин шалгахгүй: зөвхөн шинэ, хүлээгдэж/нээлттэй
    байгаа санааны үнийг татна (тайлан олшрох тусам удаашрахгүй — санаа гаргах бүрийн дараа автоматаар ажиллана)."""
    rows = _review(_read_reports(report_dir), _instruments(os.path.dirname(os.path.abspath(report_dir))), fetch, cache_path)
    try:
        from . import storage
        storage.save_reviews(rows)
    except Exception:  # noqa: BLE001
        pass
    return rows


def _review(reports, inst_by: Dict[str, dict], fetch=None, cache_path: Optional[str] = None) -> List[dict]:
    fetch = fetch or fetch_h1_since
    known = _cache_load(cache_path)
    rows = []
    busy_until: Dict[tuple, Optional[pd.Timestamp]] = {}   # (символ, чиглэл) → өмнөх санаа дуусах цаг (None = идэвхтэй)
    cache: Dict[tuple, pd.DataFrame] = {}
    done = pd.Timestamp.now(tz="UTC") - pd.Timedelta(hours=1)      # сүүлийн дууссан H1 лаа энэ үеэс өмнө эхэлсэн
    for name, rep in reports:
        if rep.get("synthetic"):
            continue
        created = pd.Timestamp(rep["created_utc"])
        created = created.tz_localize("UTC") if created.tzinfo is None else created.tz_convert("UTC")
        for idea in rep.get("ideas", []):
            k = (idea["symbol"], idea["side"])
            if k in busy_until and (busy_until[k] is None or created < busy_until[k]):
                continue                                     # өмнөх тайлангийн ижил санаа идэвхтэй — давхар тоолохгүй
            old = known.get(_row_key(name, idea["symbol"], idea["side"]))
            if old and old.get("status") in FINAL:
                rows.append(old)
                busy_until[k] = _end_time(old, created)
                continue
            base = {"file": name, "symbol": idea["symbol"], "side": idea["side"],
                    "grade": idea.get("grade"), "ev_grade": idea.get("ev_grade") or "", "score": idea.get("score"),
                    "kind": idea.get("kind"), "order_type": idea.get("order_type"), "setup": idea.get("setup"),
                    "paper": not idea.get("lots"), "intraday": intraday(idea), "expected_r": idea.get("expected_r"),
                    "created": str(created)}
            # Санаа гарсан үнийн эх сурвалжаар шалгана (MT5-аас өмнөх тайланд price_source байхгүй = Yahoo)
            src = "yahoo" if idea.get("price_source", "yahoo") == "yahoo" else "mt5"
            base["price_source"] = src
            try:
                ck = (idea["ticker"], src)              # тайлангууд цагийн дарааллаар: анхны татсан үе дараагийнхыг ч хамарна
                if ck not in cache:
                    cache[ck] = fetch(idea["ticker"], created.floor("D"), src)
                h1 = cache[ck]
                # Дуусаагүй цагийн лаагаар шийдэхгүй: дүн нэг л удаа хадгалагдана (кэш), тэр цагтаа SL/TP хүрч болно
                h1 = h1[(h1.index > created) & (h1.index <= done)] if h1 is not None and len(h1) else h1
            except (DataError, Exception) as e:  # noqa: BLE001
                rows.append({**base, "status": f"ERROR: {e}", "r": 0.0})
                busy_until[k] = created
                continue
            res = apply_cost(simulate(idea, h1), idea, inst_by.get(idea["symbol"], {}))
            rows.append({**base, **res})
            busy_until[k] = _end_time(res, created)
    _cache_save(cache_path, rows)
    return rows


def review_published(root: str, fetch=None) -> dict:
    """Энэ компьютерээс нийтэлсэн санаа бүрийн (байнгын бүртгэл, LEDGER) бодит дүн. Хувийн forward test, баазад хольж бичихгүй.
    GitHub Actions-ийн нөөц нийтлэл (компьютер унтраалттай үед) бүртгэгдэхгүй."""
    reports = _read_ledger(os.path.join(root, LEDGER))
    rows = _review(reports, _instruments(root), fetch, os.path.join(root, "cache", "published_cache.json"))
    d = {"time": pd.Timestamp.now(tz="UTC").isoformat(), "since": min((r["created_utc"][:10] for _, r in reports), default=None),
         "reports": len(reports), "summary": summarize(rows)}
    try:
        _atomic_json(os.path.join(root, "cache", PUBLISHED_FILE), d)
    except OSError:
        pass
    return {**d, "rows": rows}


def _load(path: str) -> dict:
    try:
        with open(path, encoding="utf-8") as fh:
            d = json.load(fh)
        return d if isinstance(d, dict) else {}
    except (OSError, ValueError):
        return {}


def load_published(root: str) -> dict:
    return _load(os.path.join(root, "cache", PUBLISHED_FILE))


def save_summary(root: str, summary: dict) -> None:
    """Сүүлийн forward-test тоймыг cache/forward_test.json-д хадгална (самбарын «Тойм» карт уншина)."""
    try:
        _atomic_json(os.path.join(root, "cache", SUMMARY_FILE),
                     {"time": pd.Timestamp.now(tz="UTC").isoformat(), "summary": summary})
    except OSError:
        pass


def load_summary(root: str) -> dict:
    return _load(os.path.join(root, "cache", SUMMARY_FILE))


def refresh(root: str, fetch=None) -> dict:
    """Кэштэй бүрэн forward test: мөрүүд + тойм, тоймыг хадгална. CLI, самбар, санаа гаргасны дараа — нэг л зам."""
    rows = review_all(os.path.join(root, "reports"), fetch=fetch, cache_path=os.path.join(root, "cache", CACHE_FILE))
    s = summarize(rows)
    save_summary(root, s)
    return {"rows": rows, "summary": s}


def summary_line(s: dict, title: str = "Forward test") -> str:
    """Нэг мөр: «Forward test: 50 хаагдсан, дундаж +0.327R (95%: -0.056…+0.709) — дүгнэлт»."""
    a = s.get("all") or {}
    if not a.get("n"):
        return f"{title}: хаагдсан санаа алга (хүлээгдэж/нээлттэй {s.get('pending', 0)})."
    ci = f" (95%: {a['ci_low']:+.3f}…{a['ci_high']:+.3f})" if a["n"] >= MIN_CI and a.get("ci_low") is not None else ""
    return f"{title}: {a['n']} хаагдсан, дундаж {a['avg_r']:+.3f}R{ci} — {s.get('verdict', '')}"


def _stats(rs: List[dict]) -> dict:
    n = len(rs)
    if not n:
        return {"n": 0}
    r = [float(x["r"]) for x in rs]
    avg = sum(r) / n
    sd = math.sqrt(sum((v - avg) ** 2 for v in r) / (n - 1)) if n > 1 else 0.0
    se = sd / math.sqrt(n) if n > 1 else None
    days: Dict[str, float] = {}                       # нэг өдрийн санаанууд нэг хөдөлгөөнөөс хамаардаг → өдрөөр бүлэглэсэн алдаа
    for x, v in zip(rs, r):
        days[str(x.get("created"))[:10]] = days.get(str(x.get("created"))[:10], 0.0) + v - avg
    if len(days) > 1:
        se = max(se, math.sqrt(sum(v * v for v in days.values()) * len(days) / (len(days) - 1)) / n)
    wins = sum(1 for x in rs if x["r"] > 0)
    return {"n": n, "wins": wins, "win_rate": round(wins / n, 3), "avg_r": round(avg, 3), "total_r": round(sum(r), 2),
            "ci_low": round(avg - 1.96 * se, 3) if se is not None else None,
            "ci_high": round(avg + 1.96 * se, 3) if se is not None else None}


def summarize(rows: List[dict]) -> dict:
    """Хаагдсан (WIN/LOSS/TIME) санааны forward-test тойм, зардлын дараах R. 95%-ийн итгэлийн завсар 0-ийг агуулж
    байвал давуу тал БАТЛАГДААГҮЙ гэсэн үг (жижиг түүвэрт ихэнхдээ ийм байна)."""
    done = [x for x in rows if x.get("status") in RESOLVED]
    out = {"all": _stats(done), "pending": sum(1 for x in rows if x.get("status") in ("PENDING", "OPEN")),
           "expired": sum(1 for x in rows if x.get("status") == "EXPIRED"),
           "exits": {k: sum(1 for x in done if x["status"] == k) for k in RESOLVED},
           # Үнэ нь хараахан алга: зах зээл хаалттай, эсвэл брокерын үнээр гарсан санаанд MT5 хаалттай (fetch_h1_since)
           "no_price": len({(x.get("symbol"), x.get("side")) for x in rows if x.get("status") == "NO_DATA"})}
    for key, fn in (("by_kind", lambda x: x.get("kind") or "?"), ("by_order", lambda x: x.get("order_type") or "?"),
                    ("by_ev_grade", lambda x: x.get("ev_grade") or "—"),
                    ("by_mode", lambda x: "paper" if x.get("paper") else "lots")):
        groups: Dict[str, List[dict]] = {}
        for x in done:
            groups.setdefault(fn(x), []).append(x)
        out[key] = {g: _stats(v) for g, v in sorted(groups.items())}
    a = out["all"]
    if a["n"] < MIN_CI:
        out["verdict"] = f"Түүвэр бага ({a['n']} хаагдсан) — дүгнэлт хийхэд дор хаяж 30–50 хэрэгтэй."
    elif a.get("ci_low") is not None and a["ci_low"] > 0:
        out["verdict"] = "Зардлын дараах дундаж R-ийн 95% доод хязгаар эерэг — forward test давуу тал харуулж байна."
    elif a.get("ci_high") is not None and a["ci_high"] < 0:
        out["verdict"] = "Зардлын дараах дундаж R-ийн 95% дээд хязгаар сөрөг — эдгээр санаа мөнгө алддаг нь батлагдлаа."
    else:
        out["verdict"] = "95%-ийн завсар 0-ийг агуулж байна — давуу тал батлагдаагүй."
    return out
