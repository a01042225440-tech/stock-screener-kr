# -*- coding: utf-8 -*-
"""백테스트: 1차 규칙(v1 근사) vs 새 규칙(v2), 조건별 분석, 과최적화 점검.

  python backtest.py                 # 네이버에서 코스피·코스닥 전 종목 일봉 수집 후 실행
  python backtest.py --synthetic     # 가상 데이터로 동작 시험
결과: out/backtest/summary.json, report.md, chosen.json, trades.csv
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
from common import BASE, add_indicators, ew_index, fetch_many, get_universe, jdump, now_kst  # noqa: E402
from engine import Bars, simulate, stats  # noqa: E402
from rules import V2, filter_raw, plans_from_raw, raw_breakouts, v1_signals  # noqa: E402

IS = (pd.Timestamp("2022-01-01"), pd.Timestamp("2024-12-31"))
OOS_START = pd.Timestamp("2025-01-01")
PAPER1 = (pd.Timestamp("2026-11-09"), pd.Timestamp("2026-12-08"))

GRID = dict(
    vol_mult=[1.0, 1.5, 2.0],
    regime=[True, False],
    rank=["rs60", "vol"],
    exits=[(1.0, 2.0), (1.5, 3.0), (2.0, 4.0)],
    max_hold=[10, 15, 25],
    stop_cap=[0.06, 0.08, 0.10],
)


def log(*a):
    print(*a, flush=True)


def synthetic():
    rng = np.random.default_rng(7)
    days = pd.bdate_range("2021-01-04", now_kst().strftime("%Y-%m-%d"))
    data, uni = {}, []
    for k in range(200):
        mu, sig = rng.normal(0.0003, 0.001), rng.uniform(0.015, 0.04)
        r = rng.normal(mu, sig, len(days)) + (rng.random(len(days)) < 0.01) * rng.normal(0.08, 0.05, len(days))
        c = np.maximum(8000 * np.exp(np.cumsum(r)), 300)
        o = c * np.exp(rng.normal(0, sig / 3, len(days)))
        h = np.maximum(o, c) * (1 + rng.uniform(0, sig, len(days)))
        lo = np.minimum(o, c) * (1 - rng.uniform(0, sig, len(days)))
        v = rng.lognormal(float(os.environ.get("BB2_SYN_VOL", "14")), 0.5, len(days)) * (1 + 5 * (r > 0.05))
        code = f"{k:05d}0"
        data[code] = pd.DataFrame(dict(open=o, high=h, low=lo, close=c, volume=v), index=days)
        uni.append(dict(code=code, name=f"가상{k}", market="KOSDAQ", halted=False))
    return uni, data


def bucket_table(df, col, edges, labels):
    out = []
    cat = pd.cut(df[col], edges, labels=labels) if edges is not None else df[col]
    for seg, part in (("IS", df[df["date"] <= IS[1]]), ("OOS", df[df["date"] >= OOS_START])):
        g = part.groupby(cat.loc[part.index], observed=True)["ret"]
        for k, s in g:
            out.append(dict(feature=col, bucket=str(k), seg=seg, n=int(len(s)), win=float((s > 0).mean() * 100),
                            avg=float(s.mean()), med=float(s.median())))
    return out


def fmt(x, d=1):
    return "-" if x is None or (isinstance(x, float) and (math.isnan(x) or math.isinf(x))) else f"{x:,.{d}f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--out", default=os.path.join(BASE, "out", "backtest"))
    ap.add_argument("--start", default="20210101")
    args = ap.parse_args()
    t0 = time.time()
    os.makedirs(args.out, exist_ok=True)

    if args.synthetic:
        uni, data = synthetic()
    else:
        log("[1] 종목 목록")
        uni = get_universe()
        log(f"  · {len(uni):,}종목")
        log("[2] 일봉 수집")
        data = fetch_many([u["code"] for u in uni], args.start, now_kst().strftime("%Y%m%d"), workers=8, log=log)
    names = {u["code"]: u["name"] for u in uni}
    log(f"  · 시세 받은 종목 {len(data):,}")

    log("[3] 지표·국면")
    ind = {c: add_indicators(df) for c, df in data.items() if len(df) >= 130}
    idx = ew_index({c: df for c, df in data.items()})
    regime = idx > idx.rolling(60).mean()
    days = [d for d in sorted(idx.index) if d >= IS[0]]
    bars = Bars(ind)

    log("[4] 신호 표")
    parts = [raw_breakouts(c, names.get(c, c), df, regime) for c, df in ind.items()]
    raw = pd.concat([x for x in parts if len(x)], ignore_index=True)
    raw["date"] = pd.to_datetime(raw["date"])
    for col in ("trend", "ma_align", "regime", "squeeze"):
        raw[col] = raw[col].astype(bool)
    raw = raw[raw["date"] >= IS[0]].reset_index(drop=True)
    v1c = {}
    for c, df in ind.items():
        for s in v1_signals(c, names.get(c, c), df):
            if s["date"] >= IS[0]:
                v1c.setdefault(s["date"], []).append(s)
    log(f"  · 더블돌파 원신호 {len(raw):,}건, v1 신호 {sum(map(len, v1c.values())):,}건")

    # ── 조건별 분석: 모든 원신호를 v2 기본 청산 규칙으로 따로따로 거래해 본 결과
    log("[5] 조건별 분석")
    base = dict(V2, vol_mult=0, clv_min=-1, chg_max=9, min_value=10e8, min_price=1000, regime=False)
    allp = plans_from_raw(raw, base)
    res_all = simulate(bars, allp, days, fixed_budget=1_000_000)
    tr = pd.DataFrame([dict(code=t["code"], date=t["signal_date"], ret=t["ret"]) for t in res_all["closed"]])
    if tr.empty:
        tr = pd.DataFrame(columns=["code", "date", "ret"])
    tr["date"] = pd.to_datetime(tr["date"])
    feat = raw.merge(tr, on=["code", "date"], how="inner")
    feats = []
    if len(feat):
        feats += bucket_table(feat, "vol_ratio", [0, 1, 1.5, 2, 3, 1e9], ["<1", "1-1.5", "1.5-2", "2-3", "3+"])
        feats += bucket_table(feat, "clv", [-1, 0.4, 0.6, 0.8, 2], ["<0.4", "0.4-0.6", "0.6-0.8", "0.8+"])
        feats += bucket_table(feat, "chg", [-1, 0.03, 0.06, 0.10, 0.15, 1], ["<3%", "3-6%", "6-10%", "10-15%", "15%+"])
        feats += bucket_table(feat, "ret60", [-9, 0, 0.2, 0.5, 1, 99], ["<0", "0-20%", "20-50%", "50-100%", "100%+"])
        feats += bucket_table(feat, "dist_hi250", [-9, -0.3, -0.15, -0.05, 9], ["-30%↓", "-30~-15%", "-15~-5%", "신고가권"])
        feats += bucket_table(feat, "value20", [0, 20e8, 50e8, 200e8, 1e15], ["10-20억", "20-50억", "50-200억", "200억+"])
        for col in ("trend", "ma_align", "regime", "squeeze"):
            feats += bucket_table(feat, col, None, None)
    log(f"  · 따로 거래한 원신호 {len(feat):,}건 (전체 시뮬레이션 {len(res_all['closed']):,}건)")

    # ── 1차 규칙(v1 근사)과 v2 기본값
    def run(cands):
        return simulate(bars, cands, days)

    log("[6] v1 근사 / v2 기본값")
    r_v1 = run(v1c)
    r_v2d = run(plans_from_raw(filter_raw(raw, V2), V2))
    rows = {}
    for nm, r in (("v1", r_v1), ("v2_default", r_v2d)):
        rows[nm] = dict(all=stats(r, start=IS[0]), IS=stats(r, start=IS[0], end=IS[1]), OOS=stats(r, start=OOS_START))

    # ── 그리드(과최적화 점검: 3년으로 고르고 그 뒤 2년으로 확인)
    log("[7] 그리드")
    grid = []
    keys = list(GRID)
    for combo in itertools.product(*[GRID[k] for k in keys]):
        p = dict(V2)
        for k, v in zip(keys, combo):
            if k == "exits":
                p["t1_r"], p["t2_r"] = v
            else:
                p[k] = v
        r = run(plans_from_raw(filter_raw(raw, p), p))
        si, so = stats(r, start=IS[0], end=IS[1]), stats(r, start=OOS_START)
        grid.append(dict(params={k: p[k] for k in ("vol_mult", "regime", "rank", "t1_r", "t2_r", "max_hold", "stop_cap")},
                         IS=si, OOS=so))
    def mar(s):
        if s.get("trades", 0) < 40 or "cagr" not in s:
            return -1e9
        return s["cagr"] / max(abs(s["mdd"]), 5)
    grid.sort(key=lambda g: mar(g["IS"]), reverse=True)
    best = grid[0]
    top10_oos = [g["OOS"].get("total_ret") for g in grid[:10] if g["OOS"].get("total_ret") is not None]
    all_oos = [g["OOS"].get("total_ret") for g in grid if g["OOS"].get("total_ret") is not None]
    log(f"  · {len(grid)}개 조합, IS 1위 {best['params']}")

    chosen = dict(V2, **best["params"])
    r_best = run(plans_from_raw(filter_raw(raw, chosen), chosen))
    rows["v2_chosen"] = dict(all=stats(r_best, start=IS[0]), IS=stats(r_best, start=IS[0], end=IS[1]),
                             OOS=stats(r_best, start=OOS_START))

    # ── 1차 모의매매 기간(11/9~12/8) 따로
    pdays = [d for d in days if PAPER1[0] <= d <= PAPER1[1]]
    p1 = {}
    if pdays:
        for nm, cands in (("v1", v1c), ("v2_chosen", plans_from_raw(filter_raw(raw, chosen), chosen))):
            r = simulate(bars, cands, pdays)
            p1[nm] = dict(stats(r), trades_list=[dict(name=t["name"], buy=t["buy_date"], sell=t["exit_date"],
                                                      ret=round(t["ret"], 2), reason=t["exit_reason"]) for t in r["closed"]])

    # ── 저장
    summary = dict(run_at=now_kst().strftime("%Y-%m-%d %H:%M"), synthetic=args.synthetic, universe=len(uni),
                   fetched=len(data), period=[days[0], days[-1]] if days else None, IS=list(IS), OOS_start=OOS_START,
                   raw_signals=len(raw), rows=rows, grid_top=grid[:15], grid_n=len(grid),
                   oos_top10_median=float(np.median(top10_oos)) if top10_oos else None,
                   oos_all_median=float(np.median(all_oos)) if all_oos else None,
                   chosen=chosen, features=feats, paper1=p1, elapsed=round(time.time() - t0))
    jdump(summary, os.path.join(args.out, "summary.json"))
    jdump(dict(params=chosen, chosen_at=summary["run_at"], synthetic=args.synthetic), os.path.join(args.out, "chosen.json"))
    pd.DataFrame([dict(code=t["code"], name=t["name"], signal_date=t["signal_date"], buy_date=t["buy_date"],
                       exit_date=t["exit_date"], avg=round(t["avg"]), stop=t["plan"]["stop"], t1=t["plan"]["t1"],
                       t2=t["plan"]["t2"], ret=round(t["ret"], 2), reason=t["exit_reason"]) for t in r_best["closed"]]
                 ).to_csv(os.path.join(args.out, "trades_v2_chosen.csv"), index=False, encoding="utf-8-sig")
    write_md(summary, os.path.join(args.out, "report.md"))
    log(f"[끝] {summary['elapsed']}초")


def write_md(S, path):
    L = [f"# 볼린저 더블돌파 v2 백테스트 ({S['run_at']}){' — 가상 데이터 시험' if S['synthetic'] else ''}", "",
         f"- 대상: 코스피·코스닥 보통주 {S['fetched']:,}종목(현재 상장 종목 기준), 원신호 {S['raw_signals']:,}건",
         "- 조건: 자본 100만원, 동시 3종목, 수수료 0.015%×2·거래세 0.20%·미끄러짐 0.1%, 손절은 1% 더 불리하게 체결 가정",
         "- 고르기 구간(IS) 2022~2024, 확인 구간(OOS) 2025~현재", ""]
    L.append("| 규칙 | 구간 | 거래 | 승률 | 평균/거래 | 손익비(PF) | 누적 | 연환산 | 최대낙폭 |")
    L.append("|---|---|---|---|---|---|---|---|---|")
    for nm, lab in (("v1", "1차 규칙(근사)"), ("v2_default", "v2 기본값"), ("v2_chosen", "v2 선택값")):
        for seg in ("IS", "OOS"):
            s = S["rows"][nm][seg]
            L.append(f"| {lab} | {seg} | {s.get('trades', 0)} | {fmt(s.get('win_rate'))}% | {fmt(s.get('avg_ret'), 2)}% | "
                     f"{fmt(s.get('profit_factor'), 2)} | {fmt(s.get('total_ret'))}% | {fmt(s.get('cagr'))}% | {fmt(s.get('mdd'))}% |")
    L += ["", f"선택값: {S['chosen']}", "",
          f"과최적화 점검: IS 상위 10개 조합의 OOS 누적 중앙값 {fmt(S['oos_top10_median'])}%, 전체 {S['grid_n']}개 조합 OOS 중앙값 {fmt(S['oos_all_median'])}%", ""]
    if S.get("paper1"):
        L.append("## 1차 모의매매 기간(11/9~12/8) 재현")
        for nm, s in S["paper1"].items():
            L.append(f"- {nm}: 거래 {s.get('trades', 0)}건, 승률 {fmt(s.get('win_rate'))}%, 누적 {fmt(s.get('total_ret'))}%")
    L += ["", "## 조건별 분석(원신호를 하나씩 따로 거래)", "| 조건 | 구간 | 값 | 건수 | 승률 | 평균 |", "|---|---|---|---|---|---|"]
    for f in S["features"]:
        L.append(f"| {f['feature']} | {f['seg']} | {f['bucket']} | {f['n']} | {fmt(f['win'])}% | {fmt(f['avg'], 2)}% |")
    with open(path, "w", encoding="utf-8") as fp:
        fp.write("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
