# -*- coding: utf-8 -*-
"""공통: 시세 수집(네이버), 종목 목록, 지표, 호가 단위, 캐시.

데이터는 GitHub Actions 러너에서 받는다(이 저장소의 기존 시스템과 같은 네이버 주소).
"""
from __future__ import annotations

import datetime as dt
import json
import math
import os
import pickle
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import pandas as pd

try:
    import requests
except ImportError:  # 로컬 시험용
    requests = None

KST = dt.timezone(dt.timedelta(hours=9))
BASE = os.path.dirname(os.path.abspath(__file__))
HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                  "(KHTML, like Gecko) Chrome/130.0 Safari/537.36",
    "Referer": "https://finance.naver.com/",
}


def now_kst() -> dt.datetime:
    return dt.datetime.now(KST)


# ─────────────────────────── 호가 단위 (2023-01-25 이후 코스피·코스닥 공통) ───────────────────────────
def tick_size(p: float) -> int:
    if p < 2000:
        return 1
    if p < 5000:
        return 5
    if p < 20000:
        return 10
    if p < 50000:
        return 50
    if p < 200000:
        return 100
    if p < 500000:
        return 500
    return 1000


def tick_down(p: float) -> int:
    """호가 단위로 내림(매수 지정가·손절가처럼 보수적으로 낮춰야 하는 값)"""
    if p <= 0:
        return 0
    t = tick_size(p)
    v = int(math.floor(p / t + 1e-9) * t)
    # 경계(예: 2000 바로 아래)에서 단위가 바뀌는 경우 보정
    t2 = tick_size(v)
    return int(math.floor(v / t2 + 1e-9) * t2)


def tick_up(p: float) -> int:
    """호가 단위로 올림(목표가처럼 보수적으로 높여야 하는 값)"""
    if p <= 0:
        return 0
    t = tick_size(p)
    v = int(math.ceil(p / t - 1e-9) * t)
    t2 = tick_size(v)
    return int(math.ceil(v / t2 - 1e-9) * t2)


# ─────────────────────────── 네이버 수집 ───────────────────────────
_tls = threading.local()


def _session():
    s = getattr(_tls, "s", None)
    if s is None:
        s = requests.Session()
        s.headers.update(HEADERS)
        _tls.s = s
    return s


def _get(url, params=None, timeout=15, tries=3):
    last = None
    for i in range(tries):
        try:
            r = _session().get(url, params=params, timeout=timeout)
            if r.status_code == 200:
                return r
            last = RuntimeError(f"HTTP {r.status_code}")
        except Exception as e:  # 일시 오류 재시도
            last = e
        time.sleep(0.7 * (i + 1))
    raise last


def parse_sise(text: str) -> pd.DataFrame:
    """fchart siseJson 응답 → 일봉 DataFrame(index=날짜, open high low close volume)"""
    rows = []
    for line in text.strip().split("\n"):
        line = line.strip().rstrip(",")
        if not (line.startswith("[") and ("'2" in line or '"2' in line)):
            continue
        parts = [p.strip().strip("'\"") for p in line.strip("[]").split(",")]
        if len(parts) < 6:
            continue
        try:
            d = pd.Timestamp(dt.datetime.strptime(parts[0].strip(), "%Y%m%d"))
            o, h, l, c = (float(x) for x in parts[1:5])
            v = float(parts[5])
        except Exception:
            continue
        if c <= 0:
            continue
        if o <= 0:  # 거래정지일 등
            o = h = l = c
        rows.append((d, o, h, l, c, v))
    if not rows:
        return pd.DataFrame(columns=["open", "high", "low", "close", "volume"])
    df = pd.DataFrame(rows, columns=["date", "open", "high", "low", "close", "volume"]).set_index("date")
    return df[~df.index.duplicated(keep="last")].sort_index()


def fetch_daily(code: str, start: str, end: str) -> pd.DataFrame:
    r = _get("https://fchart.stock.naver.com/siseJson.naver",
             params=dict(symbol=code, requestType="1", startTime=start, endTime=end, timeframe="day"))
    return parse_sise(r.text)


ETF_PAT = re.compile(r"^(KODEX|TIGER|KBSTAR|RISE|ACE|SOL|HANARO|ARIRANG|KOSEF|PLUS|TIMEFOLIO|KIWOOM|"
                     r"WON|BNK|UNICORN|FOCUS|TREX|마이티|파워|히어로즈|에셋플러스|VITA|DAISHIN343|1Q|KCGI|"
                     r"\S+ ETN|QV |신한 |미래에셋 |삼성 |KB |NH |하나 |한투 |메리츠 )")


def is_common_stock(code: str, name: str, end_type=None) -> bool:
    if end_type and str(end_type).lower() != "stock":
        return False
    if not re.fullmatch(r"\d{5}0", code):  # 우선주 등 제외
        return False
    if "스팩" in name or "ETN" in name or "리츠" in name or ETF_PAT.match(name):
        return False
    if name.endswith(("우", "우B", "우C")):
        return False
    return True


def get_universe() -> list[dict]:
    """코스피·코스닥 보통주(시총순). 거래정지 종목은 표시만 해 둔다."""
    out = []
    for mk in ("KOSPI", "KOSDAQ"):
        page = 1
        while page <= 60:
            r = _get(f"https://m.stock.naver.com/api/stocks/marketValue/{mk}",
                     params=dict(page=page, pageSize=100))
            js = r.json() or {}
            stocks = js.get("stocks") or []
            if not stocks:
                break
            for d in stocks:
                code = str(d.get("itemCode") or "")[:6]
                name = str(d.get("stockName") or "").strip()
                if not (code and name and is_common_stock(code, name, d.get("stockEndType"))):
                    continue
                tst = d.get("tradeStopType") or {}
                halted = (tst.get("name", "") if isinstance(tst, dict) else str(tst)).upper() == "HALTED"
                out.append(dict(code=code, name=name, market=mk, halted=halted))
            total = js.get("totalCount") or 0
            if len(stocks) < 100 or (total and page * 100 >= total):
                break
            page += 1
            time.sleep(0.05)
    return out


def fetch_many(codes: list[str], start: str, end: str, workers: int = 8, log=print) -> dict:
    data, fails = {}, 0
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(fetch_daily, c, start, end): c for c in codes}
        for i, f in enumerate(as_completed(futs), 1):
            c = futs[f]
            try:
                df = f.result()
                if len(df):
                    data[c] = df
            except Exception:
                fails += 1
            if i % 200 == 0 or i == len(codes):
                log(f"  · 시세 {i:,}/{len(codes):,} (실패 {fails})")
    return data


def load_cache(path):
    if os.path.exists(path):
        with open(path, "rb") as f:
            return pickle.load(f)
    return None


def save_cache(obj, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "wb") as f:
        pickle.dump(obj, f, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(tmp, path)


def get_quote(code: str) -> dict | None:
    """장중 현재가(네이버 모바일 basic). 반환: price, high, low, open, traded_at"""
    try:
        r = _get(f"https://m.stock.naver.com/api/stock/{code}/basic", timeout=6, tries=2)
        js = r.json()
        num = lambda k: float(str(js.get(k, "0")).replace(",", "") or 0)
        return dict(price=num("closePrice"), traded_at=js.get("localTradedAt"),
                    status=js.get("marketStatus"))
    except Exception:
        return None


def get_today_ohlc(code: str) -> dict | None:
    """당일 분봉을 모아 09:00 이후 시가·고가·저가·현재가(장중 손절·목표 도달 확인용)"""
    try:
        r = _get(f"https://api.stock.naver.com/chart/domestic/item/{code}/minute", timeout=8, tries=2)
        bars = json.loads(r.text)
        ymd = now_kst().strftime("%Y%m%d")
        bars = [b for b in bars if str(b.get("localDateTime", ""))[:8] == ymd
                and "0900" <= str(b.get("localDateTime", ""))[8:12] <= "1531"]
        if not bars:
            return None
        f = lambda b, k: float(b[k])
        return dict(open=f(bars[0], "openPrice"), high=max(f(b, "highPrice") for b in bars),
                    low=min(f(b, "lowPrice") for b in bars), price=f(bars[-1], "currentPrice"),
                    asof=str(bars[-1].get("localDateTime")))
    except Exception:
        return None


# ─────────────────────────── 지표 ───────────────────────────
def add_indicators(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    c, o, h, l, v = (df[k] for k in ("open", "high", "low", "close", "volume")) if False else \
        (df["close"], df["open"], df["high"], df["low"], df["volume"])
    ma20 = c.rolling(20).mean()
    sd20 = c.rolling(20).std(ddof=0)
    df["ma20"], df["bb_up"], df["bb_lo"] = ma20, ma20 + 2 * sd20, ma20 - 2 * sd20
    m4 = o.rolling(4).mean()
    s4 = o.rolling(4).std(ddof=0)
    df["b4_up"], df["b4_mid"] = m4 + 4 * s4, m4
    bw = (8 * s4) / m4
    df["squeeze"] = bw.rolling(60, min_periods=30).rank(pct=True, method="max") <= 0.30
    df["ma60"] = c.rolling(60).mean()
    df["ma120"] = c.rolling(120).mean()
    above = (c > df["bb_up"]) & (c > df["b4_up"])
    df["db_up"] = above & (c > o) & ~above.shift(1, fill_value=False)
    df["origin_low"] = l.rolling(10, min_periods=1).min()
    df["vol20p"] = v.rolling(20).mean().shift(1)
    df["value20"] = (c * v).rolling(20).mean()
    df["chg"] = c / c.shift(1) - 1
    rng = (h - l).replace(0, np.nan)
    df["clv"] = ((c - l) / rng).fillna(0.5)
    df["ret60"] = c / c.shift(60) - 1
    df["ma120_up5"] = df["ma120"] > df["ma120"].shift(5)
    df["ma120_up20"] = df["ma120"] > df["ma120"].shift(20)
    return df


def ew_index(data: dict) -> pd.Series:
    """유니버스 동일가중 지수(일간 수익률 평균, ±30% 제한) — 시장 국면 판정용"""
    rets = []
    for df in data.values():
        r = df["close"].pct_change().clip(-0.3, 0.3)
        rets.append(r)
    if not rets:
        return pd.Series(dtype=float)
    m = pd.concat(rets, axis=1).mean(axis=1, skipna=True).fillna(0)
    return (1 + m).cumprod()


def jdump(obj, path):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)

    def conv(o):
        if isinstance(o, (pd.Timestamp, dt.date, dt.datetime)):
            return o.strftime("%Y-%m-%d")
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (np.floating,)):
            return None if math.isnan(o) else float(o)
        if isinstance(o, (np.bool_,)):
            return bool(o)
        return str(o)

    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=1, default=conv)
    os.replace(tmp, path)


def jload(path, default=None):
    if not os.path.exists(path):
        return default
    with open(path, encoding="utf-8") as f:
        return json.load(f)
