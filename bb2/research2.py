# -*- coding: utf-8 -*-
"""대형주·지수 방식 검증(같은 기준: 비용 포함, 2022~2024로 고르고 2025~현재로 확인).

  IDX  지수 추세 따라가기 : 코스피200·코스닥150 ETF를 지수가 이동평균선 위면 보유, 아래면 현금
  LROT 대형주 모멘텀 교체 : 그날까지 거래대금 상위 100·200 종목 중 상승률 상위 N종목으로 매주/매월 교체
  LTB  대형주 신고가 추세 : 거래대금 상위 종목의 250일 신고가 돌파를 사서 20·60일선 깨질 때까지 보유
  PBX  눌림목 점검        : 앞 연구에서 승률 14%가 나온 눌림목 1위 설정의 청산 사유 분포(계산 오류 확인용)

대형주는 '오늘 시총'이 아니라 '그날까지 20일 평균 거래대금 순위'로 고른다(미래를 아는 선택을 피하려고).
"""
from __future__ import annotations

import argparse
import itertools
import os
import sys
import time
from collections import Counter

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import BASE, ew_index, fetch_daily, fetch_many, get_universe, jdump, now_kst  # noqa: E402
from engine import COST, Bars, _buy_px, _sell_net, simulate, stats  # noqa: E402
from research import CAP, IS, OOS, bench_stats, extra, fmt, gen_pb, gen_tb, log, mar, yearly  # noqa: E402

ETF_COST = dict(comm=0.00015, tax=0.0, slip=0.0005, stop_slip=0.0)   # 국내 주식형 ETF는 매도 거래세 없음
ETFS = {"069500": "KODEX 200(코스피200)", "229200": "KODEX 코스닥150"}
IDXSYM = {"069500": "KOSPI", "229200": "KOSDAQ"}


# ─────────────────────────── 지수 추세 따라가기 ───────────────────────────
def sim_idx(etf: pd.DataFrame, ix: pd.Series, days, ma: int | None):
    c = ETF_COST
    e = etf.reindex(days).ffill()
    sig = pd.Series(True, index=ix.index) if ma is None else (ix > ix.rolling(ma).mean())
    sig = sig.reindex(days).ffill().fillna(False)
    cash, qty, cost, bd = float(CAP), 0, 0.0, None
    closed, daily = [], []
    for i, d in enumerate(days):
        if i > 0:
            want = bool(sig.iloc[i - 1])
            o = float(e["open"].iloc[i])
            if want and qty == 0 and o > 0:
                qty = int(cash // _buy_px(o, c))
                cost = _buy_px(o, c) * qty
                cash -= cost
                bd = d
            elif not want and qty > 0:
                net = _sell_net(o, c) * qty
                cash += net
                closed.append(dict(buy_date=bd, exit_date=d, pnl=net - cost, ret=(net / cost - 1) * 100))
                qty = 0
        daily.append(dict(date=d, equity=cash + qty * float(e["close"].iloc[i]), n=int(qty > 0)))
    return dict(closed=closed, daily=daily, open=[], fills=[], cash=cash)


# ─────────────────────────── 대형주 모멘텀 교체 ───────────────────────────
def sim_rot(P, vrank, days, kregime, p):
    dset = pd.DatetimeIndex(days)
    if p["rebal"] == "W":
        iso = dset.isocalendar()
        key = iso["year"].values.astype(int) * 100 + iso["week"].values.astype(int)
    else:
        key = dset.year.values * 100 + dset.month.values
    sig_days = set(dset[:-1][key[:-1] != key[1:]])
    reg = None if p["regime"] == "none" else kregime[p["regime"]]
    cash, hold, closed, daily, todo = float(CAP), {}, [], [], None
    for i, d in enumerate(days):
        opn = P["open"].loc[d]
        if todo is not None:
            target, todo = todo, None
            for c in list(hold):
                if c not in target:
                    px = opn.get(c)
                    if px is None or px != px:
                        continue
                    h = hold.pop(c)
                    net = _sell_net(px, COST) * h["qty"]
                    cash += net
                    closed.append(dict(code=c, buy_date=h["d"], exit_date=d, pnl=net - h["cost"], ret=(net / h["cost"] - 1) * 100))
            slots = p["n"] - len(hold)
            if slots > 0:
                bud = cash / slots
                for c in target:
                    if slots <= 0:
                        break
                    if c in hold:
                        continue
                    px = opn.get(c)
                    if px is None or px != px or px <= 0:
                        continue
                    q = int(bud // _buy_px(px, COST))
                    if q <= 0:
                        continue  # 1주 값이 배정 금액보다 비싸면 다음 순위
                    cost = _buy_px(px, COST) * q
                    cash -= cost
                    hold[c] = dict(qty=q, cost=cost, d=d)
                    slots -= 1
        cl = P["close"].loc[d]
        mv = 0.0
        for c, h in hold.items():
            x = cl.get(c)
            mv += _sell_net(x if (x is not None and x == x) else h["cost"] / h["qty"], COST) * h["qty"]
        daily.append(dict(date=d, equity=cash + mv, n=len(hold)))
        if d in sig_days and i + 1 < len(days):
            if reg is not None and not bool(reg.get(d, False)):
                todo = []
                continue
            ok = (vrank.loc[d] <= p["top"]) & (P["close"].loc[d] > P["ma60"].loc[d])
            sc = P[f"mom{p['L']}"].loc[d][ok].dropna().sort_values(ascending=False)
            rank = {c: k for k, c in enumerate(sc.index)}
            keep = [c for c in hold if rank.get(c, 10 ** 9) < p["n"] * 2]
            todo = keep + [c for c in sc.index if c not in keep][: p["n"] * 3]  # 비싼 종목 건너뛸 여유분
    return dict(closed=closed, daily=daily, open=[], fills=[], cash=cash)


def family(name, grid, runner, mint):
    rows = []
    keys = list(grid)
    for combo in itertools.product(*[grid[k] for k in keys]):
        p = dict(zip(keys, combo))
        r = runner(p)
        rows.append(dict(params=p, IS=stats(r, CAP, IS[0], IS[1]), OOS=stats(r, CAP, OOS), years=yearly(r),
                         ALL=stats(r, CAP, IS[0])))
    rows.sort(key=lambda g: mar(g["IS"], mint), reverse=True)
    oo = [g["OOS"].get("total_ret") for g in rows if g["OOS"].get("total_ret") is not None]
    log(f"  · {name}: {len(rows)}개, IS 1위 {rows[0]['params']} → OOS {rows[0]['OOS'].get('total_ret')}")
    return dict(name=name, n=len(rows), best=rows[0], top=rows[:10], all=rows,
                oos_median=float(np.median(oo)) if oo else None, oos_positive=sum(1 for x in oo if x > 0))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--out", default=os.path.join(BASE, "out", "research2"))
    args = ap.parse_args()
    t0 = time.time()
    os.makedirs(args.out, exist_ok=True)
    end = now_kst().strftime("%Y%m%d")
    if args.synthetic:
        from backtest import synthetic
        uni, data = synthetic()
    else:
        uni = get_universe()
        log(f"종목 {len(uni):,}")
        data = fetch_many([u["code"] for u in uni], "20200601", end, log=log)
    names = {u["code"]: u["name"] for u in uni}
    ind = {c: extra(df) for c, df in data.items() if len(df) >= 260}
    idx = ew_index(data)
    regime = idx > idx.rolling(60).mean()
    days = [d for d in sorted(idx.index) if d >= IS[0]]
    ixs, etf = {}, {}
    for code, sym in IDXSYM.items():
        if args.synthetic:
            ixs[sym] = idx * 10
            etf[code] = pd.DataFrame(dict(open=idx.shift(1).bfill() * 100, close=idx * 100))
        else:
            ixs[sym] = fetch_daily(sym, "20200601", end)["close"]
            etf[code] = fetch_daily(code, "20200601", end)
    kregime = {f"kospi{m}": ixs["KOSPI"] > ixs["KOSPI"].rolling(m).mean() for m in (60, 120, 200)}
    log(f"지표 {len(ind):,}종목, 거래일 {len(days)}")

    # 그날까지 20일 평균 거래대금 순위
    V = pd.DataFrame({c: df["value20"] for c, df in ind.items()}).sort_index()
    VR = V.rank(axis=1, ascending=False)
    for c, df in ind.items():
        df["vrank"] = VR[c].reindex(df.index)
    P = {k: pd.DataFrame({c: df[k] for c, df in ind.items()}).sort_index().reindex(days)
         for k in ("open", "close", "ma60", "mom60", "mom120", "mom250")}
    VRd = VR.reindex(days)
    bars = Bars(ind)

    fams = []
    # 1) 지수 추세 따라가기(+ 그냥 보유)
    fams.append(family("IDX 지수 추세 따라가기", dict(etf=list(ETFS), ma=[None, 20, 60, 120, 200]),
                       lambda p: sim_idx(etf[p["etf"]], ixs[IDXSYM[p["etf"]]], days, p["ma"]), 0))
    # 2) 대형주 모멘텀 교체
    fams.append(family("LROT 대형주 모멘텀 교체", dict(L=[60, 120, 250], n=[3, 5], top=[100, 200],
                                                    regime=["none", "kospi120", "kospi200"], rebal=["W", "M"]),
                       lambda p: sim_rot(P, VRd, days, kregime, p), 10))

    # 3) 대형주 신고가 추세
    def ltb(p):
        sub = {c: df.assign(value20=np.where(df["vrank"] <= p["top"], df["value20"], 0.0)) for c, df in ind.items()}
        q = dict(vm=1.0, stop=p["stop"], exit=p["exit"], hold=120, regime=p["regime"], rank="rs")
        return simulate(bars, gen_tb(sub, names, regime, q), days, capital=CAP, slots=3)
    fams.append(family("LTB 대형주 신고가 추세", dict(top=[100, 200], stop=[0.08, 0.12], exit=["ma20", "ma60"], regime=[True, False]),
                       ltb, 10))

    # 4) 눌림목 점검
    pb = simulate(bars, gen_pb(ind, names, regime, dict(rs=0.1, stop=0.05, exit="ma60", tgt=False, regime=True)), days, capital=CAP, slots=3)
    rc = Counter(t["exit_reason"] for t in pb["closed"])
    hold_days = [(pd.Timestamp(t["exit_date"]) - pd.Timestamp(t["buy_date"])).days for t in pb["closed"]]
    same_day = sum(1 for t in pb["closed"] if t["exit_date"] == t["buy_date"])
    gap_vs_stop = [((t["avg"] / t["plan"]["stop"]) - 1) * 100 for t in pb["closed"]]
    pbx = dict(trades=len(pb["closed"]), reasons=dict(rc), same_day_exit=same_day,
               avg_hold_days=float(np.mean(hold_days)) if hold_days else None,
               buy_to_stop_pct_median=float(np.median(gap_vs_stop)) if gap_vs_stop else None,
               sample=[dict(name=t["name"], buy=t["buy_date"], sell=t["exit_date"], avg=round(t["avg"]), stop=t["plan"]["stop"],
                            ret=round(t["ret"], 2), why=t["exit_reason"]) for t in pb["closed"][:25]])
    log("  · 눌림목 점검", pbx["reasons"], "당일 청산", same_day)

    bench = {nm: dict(IS=bench_stats(etf[c]["close"], IS[0], IS[1]), OOS=bench_stats(etf[c]["close"], OOS)) for c, nm in ETFS.items()}
    S = dict(run_at=now_kst().strftime("%Y-%m-%d %H:%M"), stocks=len(ind), days=[days[0], days[-1]],
             families=[{k: v for k, v in f.items() if k != "all"} for f in fams],
             idx_all=fams[0]["all"], bench=bench, pb_check=pbx, elapsed=round(time.time() - t0))
    jdump(S, os.path.join(args.out, "summary.json"))
    L = [f"# 대형주·지수 방식 검증 ({S['run_at']})", "",
         "- 100만원, 정수 주식 수(비싼 종목은 1주도 못 사면 다음 순위), 주식 수수료 0.015%×2·거래세 0.20%·미끄러짐 0.1%, ETF는 거래세 없음·미끄러짐 0.05%",
         "- 고르기(IS) 2022~2024 → 확인(OOS) 2025~현재. 대형주는 그날까지 거래대금 순위로 고름.", "",
         "| 방식 | IS 누적 | IS 최대낙폭 | OOS 누적 | OOS 최대낙폭 | OOS 거래 | 전체 조합 OOS 중앙값 | OOS 플러스 조합 | 연도별 |", "|---|---|---|---|---|---|---|---|---|"]
    for f in fams:
        b = f["best"]
        L.append(f"| {f['name']} {b['params']} | {fmt(b['IS'].get('total_ret'))}% | {fmt(b['IS'].get('mdd'))}% | {fmt(b['OOS'].get('total_ret'))}% | "
                 f"{fmt(b['OOS'].get('mdd'))}% | {b['OOS'].get('trades', 0)} | {fmt(f['oos_median'])}% | {f['oos_positive']}/{f['n']} | {b['years']} |")
    L += ["", "## 지수 추세 따라가기 전체", "| ETF | 이평 | IS 누적 | IS 최대낙폭 | OOS 누적 | OOS 최대낙폭 | 매매 횟수(전체) | 연도별 |", "|---|---|---|---|---|---|---|---|"]
    for g in fams[0]["all"]:
        p = g["params"]
        n_all = g["IS"].get("trades", 0) + g["OOS"].get("trades", 0)
        L.append(f"| {ETFS[p['etf']]} | {p['ma'] or '그냥 보유'} | {fmt(g['IS'].get('total_ret'))}% | {fmt(g['IS'].get('mdd'))}% | "
                 f"{fmt(g['OOS'].get('total_ret'))}% | {fmt(g['OOS'].get('mdd'))}% | {n_all} | {g['years']} |")
    for f in fams[1:]:
        L += ["", f"## {f['name']} 상위(IS 기준)"]
        for g in f["top"]:
            L.append(f"- {g['params']} → IS {fmt(g['IS'].get('total_ret'))}%(MDD {fmt(g['IS'].get('mdd'))}%), "
                     f"OOS {fmt(g['OOS'].get('total_ret'))}%(MDD {fmt(g['OOS'].get('mdd'))}%, {g['OOS'].get('trades', 0)}건) {g['years']}")
    L += ["", "## 눌림목 점검", f"- 거래 {pbx['trades']}건, 청산 사유 {pbx['reasons']}, 매수 당일 청산 {pbx['same_day_exit']}건, "
          f"평균 보유 {fmt(pbx['avg_hold_days'])}일, 매수가→손절가 거리 중앙값 {fmt(pbx['buy_to_stop_pct_median'])}%"]
    with open(os.path.join(args.out, "report.md"), "w", encoding="utf-8") as fp:
        fp.write("\n".join(L) + "\n")
    log(f"끝 {S['elapsed']}초")


if __name__ == "__main__":
    main()
