# -*- coding: utf-8 -*-
"""매수 신호와 주문 가격 규칙.

- v1 : 11/10 PC 검색기 규칙을 일봉으로 근사 재현(비교 기준). 120선 눌림·윗꼬리 정리 규칙은 근사.
- v2 : 새 규칙. 더블 돌파(영상 핵심) + 추세·거래량·봉 품질·시장 국면 필터 + 가격 미리 확정형 주문.

신호는 t일 종가로 판정하고, 주문은 t+1일에 낸다(장 시작 전 예약 지정가).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from common import tick_down, tick_up

# ─────────────────────────── v2 기본값 (백테스트 그리드에서 바꿔 볼 값만 여기 둔다) ───────────────────────────
V2 = dict(
    vol_mult=1.5,        # 돌파일 거래량 ≥ 직전 20일 평균 × 1.5
    clv_min=0.6,         # 종가가 그날 범위의 위쪽 40% 안(윗꼬리 돌파 배제)
    chg_max=0.15,        # 하루 +15% 넘는 급등(상한가 근처 추격) 배제
    min_value=20e8,      # 20일 평균 거래대금 20억 이상
    min_price=2000,
    regime=True,         # 시장(동일가중 지수) 60일선 위에서만 매수
    rank="rs60",         # 순위: 60일 상승률(상대강도) 높은 순
    gap=0.03,            # 매수 지정가 = 신호일 종가 × 1.03 (그 이상 갭이면 안 산다)
    stop_cap=0.08,       # 손절: 돌파봉 저가, 단 -8%보다 멀면 -8%, -3%보다 가까우면 -3%
    stop_min=0.03,
    t1_r=1.5,            # 1차 목표 = 종가 + 손절폭 × 1.5 → 절반 매도 후 남은 절반 손절을 매수가로
    t2_r=3.0,            # 2차 목표 = 종가 + 손절폭 × 3.0 → 나머지 매도
    max_hold=15,         # 15거래일 안에 2차 목표 못 가면 다음 날 시가 정리
    ma_exit=True,        # 종가가 20일선 아래로 마감하면 다음 날 시가 정리
)


def v2_signals(code: str, name: str, df: pd.DataFrame, regime: pd.Series | None, p: dict = V2) -> list[dict]:
    """df: add_indicators 적용된 일봉. 반환: 신호 목록(날짜별)"""
    if len(df) < 130:
        return []
    c = df["close"]
    m = (df["db_up"] & (c > df["ma120"]) & df["ma120_up20"] & (df["ma20"] > df["ma60"])
         & (df["volume"] >= p["vol_mult"] * df["vol20p"]) & (df["clv"] >= p["clv_min"])
         & (df["chg"] <= p["chg_max"]) & (df["value20"] >= p["min_value"]) & (c >= p["min_price"]))
    if p.get("regime") and regime is not None:
        m &= regime.reindex(df.index).fillna(False).astype(bool)
    out = []
    for d in df.index[m.values]:
        r = df.loc[d]
        out.append(make_plan_v2(code, name, d, float(r["close"]), float(r["low"]), r, p))
    return out


def make_plan_v2(code, name, d, close, low, row, p=V2) -> dict:
    stop_raw = min(max(low, close * (1 - p["stop_cap"])), close * (1 - p["stop_min"]))
    stop = tick_down(stop_raw)
    risk = close - stop
    vr = float(row["volume"] / row["vol20p"]) if row["vol20p"] > 0 else np.nan
    rank_val = float(row["ret60"]) if p["rank"] == "rs60" else vr
    return dict(
        sys="v2", code=code, name=name, date=d, close=close,
        buy_limit=tick_down(close * (1 + p["gap"])),
        stop=stop, t1=tick_up(close + p["t1_r"] * risk), t2=tick_up(close + p["t2_r"] * risk),
        max_hold=p["max_hold"], ma_exit=p["ma_exit"], half_at_t1=True,
        rank_key=(-(rank_val if rank_val == rank_val else -9),),
        signal="더블돌파", vol_ratio=vr, ret60=float(row["ret60"]) if row["ret60"] == row["ret60"] else None,
        stop_pct=(stop / close - 1) * 100,
    )


# ─────────────────────────── v1 근사 ───────────────────────────
SIGNAL_ORDER = {"재돌파": 100, "첫 돌파": 90, "눌림목": 85, "추가 돌파": 70, "120선 눌림": 95}
TIER = {"120선 눌림": 1, "재돌파": 2, "눌림목": 3, "첫 돌파": 4, "추가 돌파": 5}


def _weekly_levels(df: pd.DataFrame):
    """주봉 매물대(피벗 고점) 확인일·가격, 주봉 44밴드 수축 구간 중심값, 주봉 120선"""
    w = df[["open", "high", "low", "close"]].resample("W-FRI").agg(
        {"open": "first", "high": "max", "low": "min", "close": "last"}).dropna()
    piv = []
    h = w["high"].values
    for i in range(2, len(h) - 2):
        if h[i] == h[i - 2:i + 3].max():
            piv.append((w.index[i + 2] - pd.Timedelta(days=4), float(h[i])))  # i+2주 월요일에 확인
    o = w["open"]
    m4, s4 = o.rolling(4).mean(), o.rolling(4).std(ddof=0)
    sq = ((8 * s4) / m4).rolling(60, min_periods=30).rank(pct=True, method="max") <= 0.30
    sqmid = [(w.index[i], float(m4.iloc[i])) for i in range(len(w)) if bool(sq.iloc[i]) and m4.iloc[i] == m4.iloc[i]]
    wma = w["close"].rolling(120).mean()
    return piv, sqmid, wma


def _v1_target(levels, d, entry, ma120_d):
    piv, sqmid, wma = levels
    cands = [p for (cd, p) in piv if cd <= d] + [p for (wd, p) in sqmid if wd <= d]
    wv = wma[wma.index <= d + pd.Timedelta(days=6)]
    if len(wv) and wv.iloc[-1] == wv.iloc[-1]:
        cands.append(float(wv.iloc[-1]))
    if ma120_d == ma120_d:
        cands.append(float(ma120_d))
    cands = [x for x in cands if x > entry * 1.02]
    return min(cands) if cands else None


def v1_signals(code: str, name: str, df: pd.DataFrame) -> list[dict]:
    if len(df) < 130:
        return []
    o, h, l, c = (df[k].values for k in ("open", "high", "low", "close"))
    db = df["db_up"].values
    org = df["origin_low"].values
    ma = df["ma120"].values
    up = (df["close"] > df["ma120"]).values & df["ma120_up5"].values
    sq = df["squeeze"].fillna(False).values
    val = df["value20"].values
    vr = (df["volume"] / df["vol20p"]).values
    levels = None
    out = []
    db_idx = np.flatnonzero(db)
    for t in range(125, len(df)):
        if not up[t] or val[t] < 10e8 or c[t] < 1000:
            continue
        sig = s = stop = None
        prev = db_idx[(db_idx < t) & (db_idx >= t - 20)]
        if db[t]:
            s, stop = t, org[t]
            if len(prev):
                p = prev[-1]
                broken = p + 1 < t and l[p + 1:t].min() < org[p]
                sig = "재돌파" if broken else "추가 돌파"
            else:
                sig = "첫 돌파"
        elif len(prev):
            s = prev[-1]
            stop = org[s]
            if l[s + 1:t + 1].min() < stop:
                continue
            if l[t] <= ma[t] * 1.02 and c[t] > ma[t]:
                sig = "120선 눌림"
            elif t - s <= 10 and l[t] <= h[s] and sq[t]:
                sig = "눌림목"
                rng = h[t] - l[t]
                if rng > 0 and abs(c[t] - o[t]) <= 0.2 * rng:  # 도지 → 타이트 손절
                    stop = max(stop, l[t])
        if sig is None:
            continue
        entry = c[t]
        if entry - stop <= 0:
            continue
        if levels is None:
            levels = _weekly_levels(df)
        d = df.index[t]
        t1 = _v1_target(levels, d, entry, ma[t])
        rr = (t1 - entry) / (entry - stop) if t1 else np.nan
        score = SIGNAL_ORDER[sig] + (5 if (vr[t] == vr[t] and vr[t] >= 2) else 0) \
            + (5 if (sq[t] and sig in ("첫 돌파", "재돌파")) else 0) + (min(rr, 10) * 1.5 if rr == rr else 0)
        out.append(dict(
            sys="v1", code=code, name=name, date=d, close=float(entry), stop=float(stop),
            t1=float(t1) if t1 else None, t2=None, buy_limit=None, max_hold=None, ma_exit=False,
            half_at_t1=False, split_mid=True, weak_ma120=(sig != "120선 눌림"),
            rank_key=(TIER[sig], -score), signal=sig, tier=TIER[sig], rr=rr,
            stop_pct=(stop / entry - 1) * 100,
        ))
    return out


# ─────────────────────────── 백테스트용: 더블 돌파 원자료 표(한 번 만들고 조건만 바꿔 거른다) ───────────────────────────
RAW_COLS = ["code", "name", "date", "close", "low", "high", "vol_ratio", "clv", "chg", "value20", "ret60",
            "trend", "ma_align", "regime", "squeeze", "dist_hi250", "bb_width", "ret5"]


def raw_breakouts(code, name, df, regime) -> pd.DataFrame:
    if len(df) < 130:
        return pd.DataFrame(columns=RAW_COLS)
    c = df["close"]
    m = df["db_up"] & (df["value20"] >= 10e8) & (c >= 1000) & df["ma120"].notna()
    if not m.any():
        return pd.DataFrame(columns=RAW_COLS)
    hi250 = df["high"].rolling(250, min_periods=120).max()
    sub = df[m]
    reg = regime.reindex(sub.index).fillna(False).astype(bool) if regime is not None else True
    return pd.DataFrame(dict(
        code=code, name=name, date=sub.index, close=sub["close"].values, low=sub["low"].values,
        high=sub["high"].values, vol_ratio=(sub["volume"] / sub["vol20p"]).values, clv=sub["clv"].values,
        chg=sub["chg"].values, value20=sub["value20"].values, ret60=sub["ret60"].values,
        trend=((sub["close"] > sub["ma120"]) & sub["ma120_up20"]).values,
        ma_align=(sub["ma20"] > sub["ma60"]).values, regime=np.asarray(reg),
        squeeze=sub["squeeze"].fillna(False).values,
        dist_hi250=(sub["close"] / hi250[m] - 1).values,
        bb_width=((sub["bb_up"] - sub["bb_lo"]) / sub["ma20"]).values,
        ret5=(sub["close"] / c.shift(5)[m] - 1).values,
    ))


def filter_raw(raw: pd.DataFrame, p: dict) -> pd.DataFrame:
    m = (raw["trend"] & raw["ma_align"] & (raw["vol_ratio"] >= p["vol_mult"]) & (raw["clv"] >= p["clv_min"])
         & (raw["chg"] <= p["chg_max"]) & (raw["value20"] >= p["min_value"]) & (raw["close"] >= p["min_price"]))
    if p.get("regime"):
        m &= raw["regime"]
    return raw[m]


def plans_from_raw(raw: pd.DataFrame, p: dict) -> dict:
    """filter_raw 결과 → {신호일: [plan...]}"""
    out = {}
    if raw.empty:
        return out
    close, low = raw["close"].values, raw["low"].values
    stop_raw = np.minimum(np.maximum(low, close * (1 - p["stop_cap"])), close * (1 - p["stop_min"]))
    for i, r in enumerate(raw.itertuples(index=False)):
        stop = tick_down(stop_raw[i])
        risk = r.close - stop
        rv = r.ret60 if p["rank"] == "rs60" else r.vol_ratio
        rv = rv if rv == rv else -9
        out.setdefault(r.date, []).append(dict(
            sys="v2", code=r.code, name=r.name, date=r.date, close=float(r.close),
            buy_limit=tick_down(r.close * (1 + p["gap"])), stop=stop,
            t1=tick_up(r.close + p["t1_r"] * risk), t2=tick_up(r.close + p["t2_r"] * risk),
            max_hold=p["max_hold"], ma_exit=p["ma_exit"], half_at_t1=True,
            rank_key=(-rv,), signal="더블돌파", vol_ratio=float(r.vol_ratio), ret60=float(r.ret60) if r.ret60 == r.ret60 else None,
            stop_pct=(stop / r.close - 1) * 100))
    return out
