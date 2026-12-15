# -*- coding: utf-8 -*-
"""다른 매매 방식 검증(더블돌파와 같은 기준: 비용 포함, 2022~2024로 고르고 2025~현재로 확인).

방식
  MR  과매도 반등   : 상승 추세(120일선 위) 종목이 2일 RSI로 크게 눌리면 사서, 5일선 위로 마감하면 판다
  PB  눌림목        : 60일 상승률 강한 종목이 20일선까지 내려와 양봉으로 버티면 산다
  TB  신고가 추세   : 250일 신고가 돌파 종목을 사서 20일선(또는 60일선) 깨질 때까지 길게 들고 간다
  MOM 모멘텀 교체   : 매주 금요일 상승률 상위 N종목으로 바꿔 탄다(시장 하락 국면엔 현금)
  기준: 코스피·코스닥 지수, 전 종목 동일가중 지수 그냥 들고 있기

  python research.py [--synthetic] [--out out/research]
"""
from __future__ import annotations

import argparse
import itertools
import math
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import BASE, add_indicators, ew_index, fetch_daily, fetch_many, get_universe, jdump, now_kst, tick_down  # noqa: E402
from engine import COST, Bars, _buy_px, _sell_net, simulate, stats  # noqa: E402

IS = (pd.Timestamp("2022-01-01"), pd.Timestamp("2024-12-31"))
OOS = pd.Timestamp("2025-01-01")
CAP = 1_000_000


def log(*a):
    print(now_kst().strftime("%H:%M:%S"), *a, flush=True)


def extra(df):
    df = add_indicators(df)
    c = df["close"]
    df["ma5"] = c.rolling(5).mean()
    df["ma10"] = c.rolling(10).mean()
    d = c.diff()
    up, dn = d.clip(lower=0), (-d).clip(lower=0)
    rs = up.ewm(alpha=0.5, adjust=False).mean() / dn.ewm(alpha=0.5, adjust=False).mean().replace(0, np.nan)
    df["rsi2"] = (100 - 100 / (1 + rs)).fillna(50)
    df["hi250p"] = df["high"].shift(1).rolling(250, min_periods=200).max()
    df["vr"] = df["volume"] / df["vol20p"]
    for L in (60, 120, 250):
        df[f"mom{L}"] = c.shift(5) / c.shift(L + 5) - 1
    return df


# ─────────────────────────── 신호 → 주문표 ───────────────────────────
def _plans(df, m, code, name, mk):
    out = {}
    for d in df.index[m.values]:
        r = df.loc[d]
        pl = mk(r)
        if pl is None:
            continue
        pl.update(code=code, name=name, date=d, close=float(r["close"]), sys="v2", half_at_t1=True)
        out.setdefault(d, []).append(pl)
    return out


def merge(dst, src):
    for d, l in src.items():
        dst.setdefault(d, []).extend(l)


def base_ok(df, minv=20e8):
    return (df["value20"] >= minv) & (df["close"] >= 2000) & df["ma120"].notna()


def gen_mr(ind, names, regime, p):
    out = {}
    for c, df in ind.items():
        m = base_ok(df) & (df["close"] > df["ma120"]) & (df["rsi2"] < p["rsi"]) & (df["chg"] > -0.15)
        if p["regime"]:
            m &= regime.reindex(df.index).fillna(False).astype(bool)
        if not m.any():
            continue

        def mk(r):
            cl = float(r["close"])
            return dict(buy_limit=(tick_down(cl * p["ent"]) if p["ent"] else None),
                        stop=(tick_down(cl * (1 - p["stop"])) if p["stop"] else 0), t1=None, t2=None,
                        max_hold=p["hold"], ma_exit=True, exit_ma="ma5", exit_dir="above",
                        rank_key=(float(r["rsi2"]),), signal="과매도 반등")
        merge(out, _plans(df, m, c, names.get(c, c), mk))
    return out


def gen_pb(ind, names, regime, p):
    out = {}
    for c, df in ind.items():
        m = (base_ok(df) & (df["close"] > df["ma60"]) & (df["ma60"] > df["ma120"]) & df["ma120_up20"]
             & (df["ret60"] >= p["rs"]) & (df["low"] <= df["ma20"] * 1.01) & (df["close"] >= df["ma20"])
             & (df["close"] > df["open"]))
        if p["regime"]:
            m &= regime.reindex(df.index).fillna(False).astype(bool)
        if not m.any():
            continue

        def mk(r):
            cl = float(r["close"])
            stop = tick_down(cl * (1 - p["stop"]))
            risk = cl - stop
            t1 = t2 = None
            if p["tgt"]:
                from common import tick_up
                t1, t2 = tick_up(cl + 2 * risk), tick_up(cl + 4 * risk)
            return dict(buy_limit=None, stop=stop, t1=t1, t2=t2, max_hold=30, ma_exit=True, exit_ma=p["exit"],
                        exit_dir="below", rank_key=(-float(r["ret60"]),), signal="눌림목")
        merge(out, _plans(df, m, c, names.get(c, c), mk))
    return out


def gen_tb(ind, names, regime, p):
    out = {}
    for c, df in ind.items():
        m = (base_ok(df) & (df["close"] >= df["hi250p"]) & (df["vr"] >= p["vm"]) & (df["close"] > df["ma120"])
             & (df["chg"] <= 0.15) & (df["clv"] >= 0.5))
        if p["regime"]:
            m &= regime.reindex(df.index).fillna(False).astype(bool)
        if not m.any():
            continue

        def mk(r):
            cl = float(r["close"])
            rk = -float(r["ret60"]) if p["rank"] == "rs" else -float(r["vr"])
            return dict(buy_limit=tick_down(cl * 1.03), stop=tick_down(cl * (1 - p["stop"])), t1=None, t2=None,
                        max_hold=p["hold"], ma_exit=True, exit_ma=p["exit"], exit_dir="below",
                        rank_key=(rk if rk == rk else 9,), signal="신고가 추세")
        merge(out, _plans(df, m, c, names.get(c, c), mk))
    return out


# ─────────────────────────── 모멘텀 교체(주간) ───────────────────────────
class Panel:
    def __init__(self, ind):
        ks = ["open", "close", "value20", "ma20", "ma60", "ma120", "mom60", "mom120", "mom250"]
        self.p = {k: pd.DataFrame({c: df[k] for c, df in ind.items()}).sort_index() for k in ks}


def sim_mom(pan, days, regime, p):
    P = pan.p
    dset = pd.DatetimeIndex(days)
    iso = dset.isocalendar()
    wk = pd.Series(iso["year"].values.astype(int) * 100 + iso["week"].values.astype(int), index=dset)
    sig_days = set(dset[:-1][wk.values[:-1] != wk.values[1:]])
    cash, hold, closed, daily = float(CAP), {}, [], []
    todo = None
    for i, d in enumerate(days):
        if todo is not None:
            target = todo
            todo = None
            opn = P["open"].loc[d] if d in P["open"].index else None
            for c in list(hold):
                if c not in target:
                    px = opn.get(c) if opn is not None else None
                    if px is None or not px == px:
                        continue
                    h = hold.pop(c)
                    net = _sell_net(px, COST) * h["qty"]
                    cash += net
                    closed.append(dict(code=c, buy_date=h["d"], exit_date=d, pnl=net - h["cost"], ret=(net / h["cost"] - 1) * 100))
            new = [c for c in target if c not in hold]
            slots = p["n"] - len(hold)
            if new and slots > 0:
                bud = cash / slots
                for c in new[:slots]:
                    px = opn.get(c) if opn is not None else None
                    if px is None or not px == px or px <= 0:
                        continue
                    q = int(bud // _buy_px(px, COST))
                    if q <= 0:
                        continue
                    cost = _buy_px(px, COST) * q
                    cash -= cost
                    hold[c] = dict(qty=q, cost=cost, d=d)
        cl = P["close"].loc[d]
        mv = sum(_sell_net(cl.get(c, np.nan) if cl.get(c, np.nan) == cl.get(c, np.nan) else h["cost"] / h["qty"], COST) * h["qty"]
                 for c, h in hold.items())
        daily.append(dict(date=d, equity=cash + mv, n=len(hold)))
        if d in sig_days and i + 1 < len(days):
            if p["regime"] and not bool(regime.get(d, False)):
                todo = []
                continue
            sc = P[f"mom{p['L']}"].loc[d]
            ok = (P["value20"].loc[d] >= 50e8) & (P["close"].loc[d] >= 2000) & (P["close"].loc[d] > P["ma60"].loc[d])
            if p["ma20"]:
                ok &= P["close"].loc[d] > P["ma20"].loc[d]
            sc = sc[ok].dropna().sort_values(ascending=False)
            rank = {c: k for k, c in enumerate(sc.index)}
            keep = [c for c in hold if rank.get(c, 10 ** 9) < p["n"] * 3]
            target = keep + [c for c in sc.index if c not in keep][: max(p["n"] - len(keep), 0)]
            todo = target
    return dict(closed=closed, daily=daily, open=[], fills=[], cash=cash)


# ─────────────────────────── 평가 ───────────────────────────
def yearly(res):
    dl = res.get("daily") or []
    if not dl:
        return {}
    s = pd.Series([x["equity"] for x in dl], index=pd.to_datetime([x["date"] for x in dl]))
    out, prev = {}, CAP
    for y, g in s.groupby(s.index.year):
        out[int(y)] = round(float(g.iloc[-1] / prev - 1) * 100, 1)
        prev = g.iloc[-1]
    return out


def mar(s, mint):
    if s.get("trades", 0) < mint or "cagr" not in s:
        return -1e9
    return s["cagr"] / max(abs(s["mdd"]), 5)


def bench_stats(series, start, end=None):
    s = series[(series.index >= start) & ((series.index <= end) if end is not None else True)].dropna()
    if len(s) < 2:
        return {}
    tot = s.iloc[-1] / s.iloc[0] - 1
    yrs = max((s.index[-1] - s.index[0]).days / 365.25, 1e-9)
    mdd = (s / s.cummax() - 1).min()
    return dict(total_ret=tot * 100, cagr=((1 + tot) ** (1 / yrs) - 1) * 100, mdd=mdd * 100)


def run_family(name, grid, runner, mint):
    rows = []
    keys = list(grid)
    for combo in itertools.product(*[grid[k] for k in keys]):
        p = dict(zip(keys, combo))
        r = runner(p)
        rows.append(dict(params=p, IS=stats(r, CAP, IS[0], IS[1]), OOS=stats(r, CAP, OOS), years=yearly(r),
                         ALL=stats(r, CAP, IS[0])))
    rows.sort(key=lambda g: mar(g["IS"], mint), reverse=True)
    oo = [g["OOS"].get("total_ret") for g in rows if g["OOS"].get("total_ret") is not None]
    t5 = [g["OOS"].get("total_ret") for g in rows[:5] if g["OOS"].get("total_ret") is not None]
    pos = sum(1 for x in oo if x > 0)
    log(f"  · {name}: {len(rows)}개 조합, IS 1위 {rows[0]['params']} → OOS {rows[0]['OOS'].get('total_ret')}")
    return dict(name=name, n=len(rows), best=rows[0], top=rows[:8], oos_median=float(np.median(oo)) if oo else None,
                oos_top5_median=float(np.median(t5)) if t5 else None, oos_positive=pos)


def fmt(x, d=1):
    return "-" if x is None or (isinstance(x, float) and (math.isnan(x) or math.isinf(x))) else f"{x:,.{d}f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--out", default=os.path.join(BASE, "out", "research"))
    args = ap.parse_args()
    t0 = time.time()
    os.makedirs(args.out, exist_ok=True)
    if args.synthetic:
        from backtest import synthetic
        uni, data = synthetic()
        bm = {}
    else:
        uni = get_universe()
        log(f"종목 {len(uni):,}")
        data = fetch_many([u["code"] for u in uni], "20201001", now_kst().strftime("%Y%m%d"), log=log)
        bm = {}
        for sym, nm in (("KOSPI", "코스피"), ("KOSDAQ", "코스닥")):
            try:
                bm[nm] = fetch_daily(sym, "20201001", now_kst().strftime("%Y%m%d"))["close"]
            except Exception as e:
                log("지수 실패", sym, e)
    names = {u["code"]: u["name"] for u in uni}
    ind = {c: extra(df) for c, df in data.items() if len(df) >= 260}
    idx = ew_index(data)
    bm["전 종목 동일가중"] = idx
    regime = idx > idx.rolling(60).mean()
    days = [d for d in sorted(idx.index) if d >= IS[0]]
    bars = Bars(ind)
    log(f"지표 {len(ind):,}종목, 거래일 {len(days)}")

    def sim(c):
        return simulate(bars, c, days, capital=CAP, slots=3)

    fams = []
    fams.append(run_family("MR 과매도 반등", dict(rsi=[5, 10, 20], ent=[0, 0.97], stop=[0, 0.10], hold=[5, 10], regime=[True, False]),
                           lambda p: sim(gen_mr(ind, names, regime, p)), 60))
    fams.append(run_family("PB 눌림목", dict(rs=[0.1, 0.3], stop=[0.05, 0.08], exit=["ma20", "ma60"], tgt=[False, True], regime=[True, False]),
                           lambda p: sim(gen_pb(ind, names, regime, p)), 40))
    fams.append(run_family("TB 신고가 추세", dict(vm=[1.0, 2.0], stop=[0.08, 0.12], exit=["ma20", "ma60"], hold=[60, 120], regime=[True, False], rank=["rs", "vol"]),
                           lambda p: sim(gen_tb(ind, names, regime, p)), 30))
    pan = Panel(ind)
    fams.append(run_family("MOM 모멘텀 교체", dict(L=[60, 120, 250], n=[3, 5], regime=[True, False], ma20=[True, False]),
                           lambda p: sim_mom(pan, days, regime, p), 30))
    bench = {k: dict(IS=bench_stats(v, IS[0], IS[1]), OOS=bench_stats(v, OOS)) for k, v in bm.items()}
    S = dict(run_at=now_kst().strftime("%Y-%m-%d %H:%M"), synthetic=args.synthetic, stocks=len(ind), days=[days[0], days[-1]],
             families=fams, bench=bench, elapsed=round(time.time() - t0))
    jdump(S, os.path.join(args.out, "summary.json"))
    L = [f"# 다른 매매 방식 검증 ({S['run_at']})", "", f"- {len(ind):,}종목(현재 상장 종목만이라 망한 종목이 빠져 결과가 실제보다 좋게 나올 수 있음)",
         "- 100만원, 동시 3종목(모멘텀은 3·5종목), 수수료 0.015%×2·거래세 0.20%·미끄러짐 0.1%, 손절은 1% 더 불리하게",
         "- 고르기(IS) 2022~2024 → 확인(OOS) 2025~현재", "",
         "| 방식 | IS 누적 | IS 최대낙폭 | OOS 누적 | OOS 최대낙폭 | OOS 거래 | 전체 조합 OOS 중앙값 | OOS 플러스 조합 | 연도별 |", "|---|---|---|---|---|---|---|---|---|"]
    for f in fams:
        b = f["best"]
        L.append(f"| {f['name']} | {fmt(b['IS'].get('total_ret'))}% | {fmt(b['IS'].get('mdd'))}% | {fmt(b['OOS'].get('total_ret'))}% | "
                 f"{fmt(b['OOS'].get('mdd'))}% | {b['OOS'].get('trades', 0)} | {fmt(f['oos_median'])}% | {f['oos_positive']}/{f['n']} | {b['years']} |")
    L += ["", "| 그냥 들고 있기 | IS 누적 | IS 최대낙폭 | OOS 누적 | OOS 최대낙폭 |", "|---|---|---|---|---|"]
    for k, v in bench.items():
        L.append(f"| {k} | {fmt(v['IS'].get('total_ret'))}% | {fmt(v['IS'].get('mdd'))}% | {fmt(v['OOS'].get('total_ret'))}% | {fmt(v['OOS'].get('mdd'))}% |")
    for f in fams:
        L += ["", f"## {f['name']} 상위 조합(IS 기준)"]
        for g in f["top"]:
            L.append(f"- {g['params']} → IS {fmt(g['IS'].get('total_ret'))}%(MDD {fmt(g['IS'].get('mdd'))}%, 승률 {fmt(g['IS'].get('win_rate'))}%), "
                     f"OOS {fmt(g['OOS'].get('total_ret'))}%(MDD {fmt(g['OOS'].get('mdd'))}%, {g['OOS'].get('trades', 0)}건)")
    with open(os.path.join(args.out, "report.md"), "w", encoding="utf-8") as fp:
        fp.write("\n".join(L) + "\n")
    log(f"끝 {S['elapsed']}초")


if __name__ == "__main__":
    main()
