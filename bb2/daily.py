# -*- coding: utf-8 -*-
"""매일 실행: 장중 감시(5분마다) + 장마감 처리(모의 장부·다음 날 주문표·보고문).

  python daily.py auto        # GitHub Actions가 부르는 기본값: 지금 시각에 맞춰 장중 감시 → 장마감 처리
  python daily.py close       # 장마감 처리만(같은 날 다시 돌려도 결과 같음)
  python daily.py monitor     # 장중 감시만
  python daily.py close --synthetic --date 2026-12-15   # 가상 데이터 시험

결과(BB2_DATA 폴더, Actions에서는 bb2-data 브랜치):
  daily/latest.json   장마감 보고·다음 거래일 주문표·보유 현황·누적 성적(report_text가 보고문)
  daily/live.json     장중 상태(마지막 확인 시각, 종목별 현재가와 할 일, 오늘 생긴 신호)
  daily/published.json 날짜별로 낸 주문표(모의 장부는 이것만 따라 계산)
  daily/ledger.json   모의 장부(체결·청산·자산 곡선)
  daily/history/YYYYMMDD.json
"""
from __future__ import annotations

import argparse
import datetime as dt
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import (BASE, KST, _get, add_indicators, ew_index, fetch_daily, fetch_many, get_quote, get_today_ohlc,  # noqa: E402
                    get_universe, jdump, jload, now_kst)
from engine import COST, Bars, _buy_px, _sell_net, simulate, stats  # noqa: E402
from rules import V2, filter_raw, plans_from_raw, raw_breakouts  # noqa: E402

PAPER_START = pd.Timestamp(os.environ.get("BB2_PAPER_START", "2026-12-16"))   # 2차 모의매매 첫 매수일
CAPITAL = 1_000_000
SLOTS = 3
MAX_PER_SECTOR = 2
DISCLAIMER = "검색기 규칙에 따른 값이며 수익 보장 아님, 손절가는 반드시 지킬 것"
DATA = os.environ.get("BB2_DATA", os.path.join(BASE, "out"))
WD = "월화수목금토일"


def log(*a):
    print(now_kst().strftime("%H:%M:%S"), *a, flush=True)


def won(x):
    return f"{int(round(x)):,}"


def md(d):
    d = pd.Timestamp(d)
    return f"{d.month}/{d.day}({WD[d.weekday()]})"


def P(*a):
    return os.path.join(DATA, *a)


# ─────────────────────────── 결과 올리기(bb2-data 브랜치) ───────────────────────────
def publish(msg):
    if not os.path.isdir(P(".git")):
        return
    try:
        subprocess.run(["git", "add", "-A"], cwd=DATA, check=True)
        if subprocess.run(["git", "diff", "--cached", "--quiet"], cwd=DATA).returncode == 0:
            return
        subprocess.run(["git", "commit", "-q", "-m", msg], cwd=DATA, check=True)
        for i in range(4):
            if subprocess.run(["git", "push", "-q", "origin", "HEAD:bb2-data"], cwd=DATA).returncode == 0:
                return
            subprocess.run(["git", "pull", "-q", "--rebase", "origin", "bb2-data"], cwd=DATA)
            time.sleep(3 * (i + 1))
        log("! push 실패")
    except Exception as e:
        log("! publish 오류", e)


# ─────────────────────────── 설정값 ───────────────────────────
def load_params():
    ch = jload(P("backtest", "chosen.json"))
    if ch and not ch.get("synthetic") and ch.get("params"):
        return dict(V2, **ch["params"]), f"백테스트 선택값({ch.get('chosen_at', '')})"
    return dict(V2), "기본값"


# ─────────────────────────── 실시간 확인(제외·재무·수급·업종) ───────────────────────────
def _num(s):
    try:
        return float(str(s).replace(",", "").replace("+", "").replace("%", "").replace("배", "").replace("원", ""))
    except Exception:
        return None


def live_check(code):
    """반환: dict(ok, why, eps, per, industry, f5, o5) — 조회 실패는 통과로 두되 표시"""
    out = dict(code=code, ok=True, why=[], eps=None, per=None, industry="0", f5=None, o5=None, checked=False)
    try:
        js = _get(f"https://m.stock.naver.com/api/stock/{code}/basic", timeout=6, tries=2).json()
        caut = str(js.get("investCautionType", "") or "").upper()
        warn = str(js.get("stockWarningType", "") or "").upper()
        if caut not in ("", "NONE", "NORMAL"):
            out["ok"] = False
            out["why"].append("투자주의·관리 표시")
        if warn not in ("", "NONE", "NORMAL"):
            out["ok"] = False
            out["why"].append("투자경고·위험 표시")
        if js.get("tradingHalt") or js.get("delistingReason"):
            out["ok"] = False
            out["why"].append("거래정지·상장폐지 사유")
        out["checked"] = True
    except Exception:
        out["why"].append("경고 여부 조회 실패")
    try:
        js = _get(f"https://m.stock.naver.com/api/stock/{code}/integration", timeout=6, tries=2).json()
        tot = {it.get("code", ""): it.get("value", "") for it in js.get("totalInfos", []) or []}
        out["eps"], out["per"] = _num(tot.get("eps")), _num(tot.get("per"))
        out["industry"] = str(js.get("industryCode", "0") or "0")
        f5 = o5 = 0
        for d in (js.get("dealTrendInfos") or [])[:5]:
            f5 += int(_num(d.get("foreignerPureBuyQuant")) or 0)
            o5 += int(_num(d.get("organPureBuyQuant")) or 0)
        out["f5"], out["o5"] = f5, o5
        if out["eps"] is not None and out["eps"] <= 0:
            out["ok"] = False
            out["why"].append("최근 주당순이익 적자")
    except Exception:
        out["why"].append("재무·수급 조회 실패")
    return out


# ─────────────────────────── 장마감 처리 ───────────────────────────
def next_bday(d):
    d = pd.Timestamp(d) + pd.Timedelta(days=1)
    while d.weekday() >= 5:
        d += pd.Timedelta(days=1)
    return d


def add_bdays(d, n):
    for _ in range(n):
        d = next_bday(d)
    return d


def close_mode(args):
    today = pd.Timestamp(args.date) if args.date else pd.Timestamp(now_kst().date())
    p, psrc = load_params()
    if args.synthetic:
        from backtest import synthetic
        uni, data = synthetic()
        data = {c: df[df.index <= today] for c, df in data.items()}
    else:
        log("종목 목록")
        uni = get_universe()
        start = (today - pd.Timedelta(days=620)).strftime("%Y%m%d")
        data = fetch_many([u["code"] for u in uni], start, today.strftime("%Y%m%d"), workers=8, log=log)
    names = {u["code"]: u["name"] for u in uni}
    have_today = sum(1 for df in data.values() if len(df) and df.index[-1] == today)
    log(f"시세 {len(data):,}종목, 오늘 봉 있는 종목 {have_today:,}")
    if have_today < 0.5 * max(len(data), 1):
        log("오늘은 장이 열리지 않았거나 일봉이 아직 없음 → 종료")
        return False

    ind = {c: add_indicators(df) for c, df in data.items() if len(df) >= 130}
    idx = ew_index(data)
    regime = idx > idx.rolling(60).mean()
    reg_today = bool(regime.get(today, False))

    # 오늘 신호
    parts = [raw_breakouts(c, names.get(c, c), df, regime)
             for c, df in ind.items() if df.index[-1] == today and bool(df["db_up"].iloc[-1])]
    parts = [x for x in parts if len(x)]
    raw = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
    if len(raw):
        raw["date"] = pd.to_datetime(raw["date"])
        raw = raw[raw["date"] == today]
        for col in ("trend", "ma_align", "regime", "squeeze"):
            raw[col] = raw[col].astype(bool)
    n_raw = len(raw)
    sig = plans_from_raw(filter_raw(raw, p), p).get(today, []) if n_raw else []
    sig.sort(key=lambda x: x["rank_key"])
    log(f"오늘 더블돌파 {n_raw}건, 조건 통과 {len(sig)}건")

    # 모의 장부: 낸 주문표만 따라 다시 계산
    published = jload(P("daily", "published.json"), {}) or {}
    cands = {}
    for ds, orders in published.items():
        d = pd.Timestamp(ds)
        if d < today:
            cands[d] = [dict(o, date=d, rank_key=(i,), sys="v2", half_at_t1=True, ma_exit=p["ma_exit"])
                        for i, o in enumerate(orders)]
    alld = sorted(idx.index)
    pre = [d for d in alld if d < PAPER_START]
    days = ([pre[-1]] if pre else []) + [d for d in alld if PAPER_START <= d <= today]
    bars = Bars(ind)
    res = simulate(bars, cands, days, capital=CAPITAL, slots=SLOTS) if days else dict(closed=[], open=[], daily=[], fills=[], cash=CAPITAL)
    st = stats(res, capital=CAPITAL)
    eq = res["daily"][-1]["equity"] if res["daily"] else CAPITAL

    # 보유 현황과 내일 할 일
    holds, sells = [], []
    for q in res["open"]:
        b = bars.get(q["code"], today)
        cl = b["close"] if b else q["last"]
        pl = q["plan"]
        deadline = add_bdays(pd.Timestamp(q["buy_date"]), int(pl["max_hold"]))
        h = dict(code=q["code"], name=q["name"], qty=int(q["qty"]), avg=round(q["avg"]), close=cl,
                 pnl_pct=round((cl / q["avg"] - 1) * 100, 2), stop=int(q["stop"]), t1=pl.get("t1"), t2=pl.get("t2"),
                 half_done=bool(q["half_done"]), buy_date=q["buy_date"], held=int(q["held"]), deadline=deadline,
                 pending=q.get("pending"))
        holds.append(h)
        if q.get("pending"):
            sells.append(h)
    keep = [h for h in holds if not h["pending"]]
    free = SLOTS - len(keep)
    cash_est = res["cash"] + sum(_sell_net(h["close"], COST) * h["qty"] for h in sells)
    cash_free = cash_est - sum(q.get("reserved", 0.0) for q in res["open"])

    # 새 매수 후보: 실시간 확인 후 업종 2개 제한
    orders, skipped = [], []
    held_codes = {h["code"] for h in holds}
    if free > 0 and sig:
        pool = [s for s in sig if s["code"] not in held_codes][:15]
        if args.synthetic:
            checks = {s["code"]: dict(ok=True, why=[], industry="0", f5=None, o5=None, eps=None, per=None) for s in pool}
        else:
            with ThreadPoolExecutor(max_workers=6) as ex:
                checks = {c["code"]: c for c in ex.map(live_check, [s["code"] for s in pool])}
        sec = {}
        budget = max(cash_free, 0) / free
        for s in pool:
            if len(orders) >= free:
                break
            ck = checks.get(s["code"], {})
            if not ck.get("ok", True):
                skipped.append(dict(name=s["name"], code=s["code"], why=", ".join(ck["why"])))
                continue
            ind_c = ck.get("industry", "0")
            if ind_c != "0" and sec.get(ind_c, 0) >= MAX_PER_SECTOR:
                skipped.append(dict(name=s["name"], code=s["code"], why="같은 업종 2종목 초과"))
                continue
            qty = int(budget // _buy_px(s["buy_limit"], COST))
            if qty <= 0:
                skipped.append(dict(name=s["name"], code=s["code"], why="1주 가격이 배정 금액보다 큼"))
                continue
            sec[ind_c] = sec.get(ind_c, 0) + 1
            orders.append(dict(code=s["code"], name=s["name"], signal_close=s["close"], buy_limit=int(s["buy_limit"]),
                               qty=qty, amount=int(qty * s["buy_limit"]), stop=int(s["stop"]), t1=int(s["t1"]),
                               t2=int(s["t2"]), max_hold=int(p["max_hold"]), stop_pct=round(s["stop_pct"], 1),
                               vol_ratio=round(s["vol_ratio"], 2), ret60=round((s["ret60"] or 0) * 100, 1),
                               foreign5=ck.get("f5"), organ5=ck.get("o5"), eps=ck.get("eps"), per=ck.get("per"),
                               notes=[w for w in ck.get("why", []) if "실패" in w]))
    plan_for = next_bday(today)
    if today >= PAPER_START - pd.Timedelta(days=7):
        published[today.strftime("%Y-%m-%d")] = orders
        jdump(dict(sorted(published.items())), P("daily", "published.json"))

    isig = index_signals(today, args.synthetic, idx)
    rtext = report_text(today, plan_for, reg_today, n_raw, len(sig), orders, skipped, holds, res, st, eq, psrc, p)
    rl = rtext.split("\n")
    rtext = "\n".join(rl[:-2] + index_text(isig, plan_for) + rl[-2:])
    latest = dict(date=today, plan_for=plan_for, made_at=now_kst().strftime("%Y-%m-%d %H:%M"), params=p,
                  params_source=psrc, regime=reg_today, raw_signals=n_raw, passed=len(sig), orders=orders,
                  skipped=skipped, holdings=holds, cash=res["cash"], equity=eq, stats=st,
                  today_fills=[f for f in res["fills"] if f["date"] == today], disclaimer=DISCLAIMER,
                  report_text=rtext, index_signals=isig, synthetic=bool(args.synthetic))
    jdump(latest, P("daily", "latest.json"))
    jdump(latest, P("daily", "history", today.strftime("%Y%m%d") + ".json"))
    jdump(dict(closed=[{k: v for k, v in t.items() if k != "plan"} | dict(plan_stop=t["plan"]["stop"], plan_t1=t["plan"]["t1"],
                                                                         plan_t2=t["plan"]["t2"]) for t in res["closed"]],
               fills=res["fills"], daily=res["daily"], cash=res["cash"]), P("daily", "ledger.json"))
    # 장중 감시 상태 초기화(다음 거래일용)
    jdump(dict(date=None, plan_for=plan_for), P("daily", "live_state.json"))
    print(rtext)
    return True


def report_text(today, plan_for, reg, n_raw, n_sig, orders, skipped, holds, res, st, eq, psrc, p):
    L = [f"📊 볼린저 더블돌파 장마감 보고 {md(today)}", ""]
    L.append("시장: " + ("상승 국면(시장 지수 60일선 위)" if reg else "하락 국면(시장 지수 60일선 아래)")
             + (" → 신규 매수 쉼" if (p.get("regime") and not reg) else ""))
    L.append(f"오늘 더블돌파 {n_raw}종목, 조건 통과 {n_sig}종목")
    tf = [f for f in res["fills"] if f["date"] == today]
    if tf:
        L += ["", "[오늘 체결(규칙 기준)]"]
        for f in tf:
            L.append(f"- {f['name']} {f['side']} {won(f['px'])}원 × {f['qty']}주 ({f['reason']})")
    L += ["", f"[{md(plan_for)} 할 일]"]
    n = 0
    for h in holds:
        if h["pending"]:
            n += 1
            L.append(f"{n}) 매도: {h['name']}({h['code']}) {h['qty']}주 전부 장 시작 시가 매도 — {h['pending']}")
    for o in orders:
        n += 1
        L.append(f"{n}) 매수: {o['name']}({o['code']}) 지정가 {won(o['buy_limit'])}원 × {o['qty']}주 (약 {won(o['amount'])}원)")
        L.append(f"   · 손절 {won(o['stop'])}원(신호일 종가 대비 {o['stop_pct']}%) 닿으면 바로 전량 매도")
        L.append(f"   · 1차 목표 {won(o['t1'])}원에서 절반 매도 → 남은 절반 손절가를 매수가로 올림")
        L.append(f"   · 2차 목표 {won(o['t2'])}원에서 나머지 매도")
        L.append(f"   · 종가가 20일선 아래면 다음 날 시가 매도, 늦어도 매수 후 {o['max_hold']}거래일 뒤 시가 매도")
        extra = []
        if o.get("foreign5") is not None:
            extra.append(f"외국인 5일 {o['foreign5']:+,}주·기관 {o['organ5']:+,}주")
        extra.append(f"거래량 {o['vol_ratio']}배, 60일 상승률 {o['ret60']}%")
        L.append("   · 참고: " + ", ".join(extra))
    if not n:
        L.append("- 새로 살 종목 없음" + (" (보유 3종목 가득)" if len([h for h in holds if not h['pending']]) >= SLOTS else ""))
    if orders:
        L.append("※ 지정가는 장 시작 전 예약 주문으로 넣고, 그날 체결 안 되면 취소합니다. 시가가 손절가보다 낮으면 사지 않습니다.")
    keep = [h for h in holds if not h["pending"]]
    if keep:
        L += ["", "[보유 중]"]
        for h in keep:
            L.append(f"- {h['name']} {h['qty']}주 · 평균 {won(h['avg'])}원 · 종가 {won(h['close'])}원({h['pnl_pct']:+.1f}%)")
            tgt = f"2차 {won(h['t2'])}원" if h["half_done"] else f"1차 {won(h['t1'])}원(절반)·2차 {won(h['t2'])}원"
            L.append(f"  손절 {won(h['stop'])}원 · 목표 {tgt} · 기한 {md(h['deadline'])} 시가")
    if skipped:
        L += ["", "[제외한 후보] " + "; ".join(f"{s['name']}({s['why']})" for s in skipped[:5])]
    L += ["", f"[모의 장부 100만원, {PAPER_START.month}/{PAPER_START.day} 시작] 평가 {won(eq)}원({(eq / CAPITAL - 1) * 100:+.1f}%)"
          + (f", 청산 {st['trades']}건 승률 {st['win_rate']:.0f}%" if st.get("trades") else ", 청산 0건")]
    L.append(f"규칙 값: {psrc}")
    L += ["", DISCLAIMER]
    return "\n".join(L)


# ─────────────────────────── 지수 ETF 120일선 신호(모의) ───────────────────────────
IDX_ETFS = [("069500", "KODEX 200", "KOSPI", "코스피"), ("229200", "KODEX 코스닥150", "KOSDAQ", "코스닥")]
IDX_MA = 120
ETF_COST = dict(comm=0.00015, tax=0.0, slip=0.0005, stop_slip=0.0)   # ETF 매도는 거래세 없음


def index_signals(today, synthetic=False, ew=None):
    """지수 종가가 120일선 위면 다음 거래일 시가에 ETF 보유, 아래면 시가에 팔고 현금.
    모의 장부는 ETF마다 100만원, PAPER_START부터 같은 규칙으로 다시 계산."""
    out = []
    start = (today - pd.Timedelta(days=400)).strftime("%Y%m%d")
    for code, name, sym, iname in IDX_ETFS:
        try:
            if synthetic:
                ix = ew * 10
                etf = pd.DataFrame(dict(open=ew.shift(1).bfill() * 100, close=ew * 100))
            else:
                ix = fetch_daily(sym, start, today.strftime("%Y%m%d"))["close"]
                etf = fetch_daily(code, start, today.strftime("%Y%m%d"))
            ix = ix[ix.index <= today]
            etf = etf[etf.index <= today]
            ma = ix.rolling(IDX_MA).mean()
            sig = (ix > ma)
            days = [d for d in etf.index if d >= PAPER_START]
            cash, qty, cost, legs = float(CAPITAL), 0, 0.0, []
            for d in days:
                prev = sig[sig.index < d]
                want = bool(prev.iloc[-1]) if len(prev) else False
                o = float(etf.loc[d, "open"])
                if want and qty == 0 and o > 0:
                    qty = int(cash // _buy_px(o, ETF_COST))
                    cost = _buy_px(o, ETF_COST) * qty
                    cash -= cost
                    legs.append(dict(date=d, side="매수", px=o, qty=qty))
                elif not want and qty > 0:
                    cash += _sell_net(o, ETF_COST) * qty
                    legs.append(dict(date=d, side="매도", px=o, qty=qty))
                    qty, cost = 0, 0.0
            cl = float(etf["close"].iloc[-1])
            eq = cash + qty * cl
            hold_next = bool(sig.iloc[-1])
            if hold_next and qty == 0:
                act = f"매수: 장 시작 시가에 약 {int(cash // _buy_px(cl, ETF_COST))}주 (현금 {won(cash)}원 기준)"
            elif not hold_next and qty > 0:
                act = f"매도: 장 시작 시가에 {qty}주 전부"
            elif hold_next:
                act = f"유지: {qty}주 계속 보유"
            else:
                act = "유지: 현금 그대로"
            out.append(dict(code=code, name=name, index=iname, index_close=round(float(ix.iloc[-1]), 2),
                            ma120=round(float(ma.iloc[-1]), 2), gap_pct=round((float(ix.iloc[-1]) / float(ma.iloc[-1]) - 1) * 100, 2),
                            signal="보유" if hold_next else "현금", action=act, etf_close=cl, qty=qty,
                            avg=round(cost / qty) if qty else None, cash=round(cash), equity=round(eq),
                            ret_pct=round((eq / CAPITAL - 1) * 100, 2),
                            today_legs=[l for l in legs if l["date"] == today]))
        except Exception as e:  # 지수 신호 실패가 종목 보고를 막지 않게
            log("지수 신호 실패", code, e)
            out.append(dict(code=code, name=name, index=iname, error=str(e)[:200]))
    return out


def index_text(sigs, plan_for):
    L = ["", f"[지수 ETF 120일선 신호 · {md(plan_for)} 할 일] (ETF마다 모의 100만원)"]
    for s in sigs:
        if s.get("error"):
            L.append(f"- {s['name']}: 오늘 시세를 못 받아 신호 없음")
            continue
        L.append(f"- {s['name']}({s['code']}): {s['index']} {s['index_close']:,} / 120일선 {s['ma120']:,} ({s['gap_pct']:+.1f}%) → {s['signal']}")
        L.append(f"  {s['action']}")
        for l in s["today_legs"]:
            L.append(f"  오늘 체결(규칙 기준): {l['side']} {won(l['px'])}원 × {l['qty']}주")
        L.append(f"  모의 평가 {won(s['equity'])}원({s['ret_pct']:+.1f}%)" + (f", 보유 {s['qty']}주 평균 {won(s['avg'])}원" if s["qty"] else ""))
    L.append("  규칙: 지수 종가가 120일선 위면 다음 날 시가에 보유, 아래면 시가에 전부 팔고 현금. 손절·목표가 없음.")
    return L


# ─────────────────────────── 장중 감시 ───────────────────────────
def is_trading_today():
    q = get_quote("005930")
    if not q or not q.get("traded_at"):
        return None
    return str(q["traded_at"])[:10] == now_kst().strftime("%Y-%m-%d")


def monitor_once(latest, state):
    today = now_kst().strftime("%Y-%m-%d")
    items, new_events = [], []
    ev = state.setdefault("flags", {})
    watch = [("보유", h) for h in latest.get("holdings", [])] + [("매수 대기", o) for o in latest.get("orders", [])]
    for role, x in watch:
        code = x["code"]
        q = get_today_ohlc(code)
        if not q:
            qq = get_quote(code)
            if not qq:
                items.append(dict(code=code, name=x["name"], role=role, status="시세 조회 실패"))
                continue
            q = dict(open=None, high=qq["price"], low=qq["price"], price=qq["price"], asof=qq["traded_at"])
        f = ev.setdefault(code, {})
        price, hi, lo, op = q["price"], q["high"], q["low"], q.get("open")
        it = dict(code=code, name=x["name"], role=role, price=price, open=op, high=hi, low=lo, asof=q.get("asof"))
        if role == "매수 대기":
            lim, stop = x["buy_limit"], x["stop"]
            if op is not None and op <= stop and "cancel" not in f and "bought" not in f:
                f["cancel"] = now_kst().strftime("%H:%M")
                new_events.append(f"{x['name']}: 시가 {won(op)}원이 손절가 {won(stop)}원 이하 → 매수 주문 취소")
            if "cancel" not in f and "bought" not in f and lo <= lim:
                f["bought"] = now_kst().strftime("%H:%M")
                new_events.append(f"{x['name']}: 지정가 {won(lim)}원 체결 구간 도달(저가 {won(lo)}원) → 매수 체결로 봄")
            if "bought" in f:
                fill = op if (op is not None and op <= lim) else lim
                x = dict(x, avg=fill, half_done=False)
                role = "오늘 매수"
            else:
                it["action"] = "주문 취소" if "cancel" in f else f"미체결 — 지정가 {won(lim)}원 그대로 두고 장 끝나면 취소"
                items.append(it)
                continue
        # 보유(또는 오늘 매수한 것) 손절·목표 확인
        stop = x["stop"]
        if f.get("t1"):
            stop = max(stop, int(x["avg"]))
        if x.get("pending") and "sold_open" not in f:
            f["sold_open"] = now_kst().strftime("%H:%M")
            new_events.append(f"{x['name']}: 오늘 시가 매도 대상({x['pending']})")
        if "stop" not in f and "t2" not in f and lo <= stop:
            f["stop"] = now_kst().strftime("%H:%M")
            new_events.append(f"{x['name']}: 손절가 {won(stop)}원 이탈(저가 {won(lo)}원) → 남은 수량 바로 매도")
        if "stop" not in f and not x.get("half_done") and "t1" not in f and x.get("t1") and hi >= x["t1"]:
            f["t1"] = now_kst().strftime("%H:%M")
            new_events.append(f"{x['name']}: 1차 목표 {won(x['t1'])}원 도달 → 절반 매도, 남은 절반 손절가를 {won(x['avg'])}원으로")
        if "stop" not in f and "t2" not in f and (x.get("half_done") or "t1" in f) and x.get("t2") and hi >= x["t2"]:
            f["t2"] = now_kst().strftime("%H:%M")
            new_events.append(f"{x['name']}: 2차 목표 {won(x['t2'])}원 도달 → 나머지 전부 매도")
        it["role"] = role
        if "stop" in f:
            it["action"] = f"손절 완료로 봄({f['stop']})"
        elif "t2" in f:
            it["action"] = f"2차 목표 전량 매도 완료로 봄({f['t2']})"
        elif x.get("pending"):
            it["action"] = "오늘 시가 매도 대상"
        else:
            gap = (price / stop - 1) * 100 if stop else 0
            it["action"] = (f"보유 유지 — 현재가 {won(price)}원, 손절 {won(stop)}원까지 {gap:.1f}%"
                            + (", 1차 익절 끝" if ("t1" in f or x.get("half_done")) else ""))
        items.append(it)
    for e in new_events:
        state.setdefault("events", []).append(dict(time=now_kst().strftime("%H:%M"), text=e))
    state.update(date=today, asof=now_kst().strftime("%Y-%m-%d %H:%M"), items=items)
    return new_events


def monitor_mode(args, until):
    latest = jload(P("daily", "latest.json"))
    if not latest:
        log("주문표 없음 → 감시 생략")
        return
    today = now_kst().strftime("%Y-%m-%d")
    if str(latest.get("plan_for"))[:10] > today:
        log("오늘 볼 주문표가 아님")
        return
    state = jload(P("daily", "live_state.json"), {}) or {}
    if state.get("date") not in (None, today):
        state = {}
    # 9시 전이면 기다림
    while now_kst() < now_kst().replace(hour=9, minute=1, second=0) and time.time() < until:
        time.sleep(30)
    tr = is_trading_today()
    if tr is False:
        log("오늘 휴장")
        return "holiday"
    sleep = int(os.environ.get("MONITOR_SLEEP", "300"))
    last_pub = 0
    while time.time() < until:
        now = now_kst()
        if now >= now.replace(hour=15, minute=36, second=0):
            break
        new = monitor_once(latest, state)
        live = dict(state, plan_for=latest.get("plan_for"), note="장중 5분마다 확인. 시세는 네이버 기준이라 몇 초~수십 초 늦을 수 있음",
                    disclaimer=DISCLAIMER)
        jdump(state, P("daily", "live_state.json"))
        jdump(live, P("daily", "live.json"))
        if new or time.time() - last_pub > 1800:
            publish(f"bb2 live {now.strftime('%m%d %H:%M')}")
            last_pub = time.time()
        for e in new:
            log("신호:", e)
        time.sleep(sleep)
    publish(f"bb2 live end {now_kst().strftime('%m%d %H:%M')}")


def _wait_window(until, done):
    """할 일이 있는 시각까지 기다린다. 평일 08:40~15:36(장중 감시) 또는 15:45 이후 장마감 처리 전.
    휴장으로 표시된 날은 건너뛴다. 예산 안에 창이 안 오면 False(다음 실행이 이어서 기다림)."""
    while True:
        now = now_kst()
        wd = now.weekday() < 5
        hol = os.path.exists(P("state", "holiday_" + now.strftime("%Y%m%d")))
        if wd and not hol:
            if now.replace(hour=8, minute=40, second=0) <= now < now.replace(hour=15, minute=36, second=0):
                return True
            if now >= now.replace(hour=15, minute=36, second=0) and not os.path.exists(done(now)):
                return True
        left = until - time.time()
        if left < 900:
            return False
        time.sleep(min(600, left - 600))


def auto_mode(args):
    start = time.time()
    until = start + 60 * float(os.environ.get("RUN_BUDGET_MIN", "340"))
    done = lambda t: P("state", "close_done_" + t.strftime("%Y%m%d"))  # noqa: E731
    if not _wait_window(until, done):
        log("예산 안에 할 일 시각이 오지 않음 → 다음 실행으로 넘김")
        return
    now = now_kst()
    if now < now.replace(hour=15, minute=36, second=0):
        if monitor_mode(args, until) == "holiday":
            hp = P("state", "holiday_" + now.strftime("%Y%m%d"))
            os.makedirs(os.path.dirname(hp), exist_ok=True)
            open(hp, "w").write(now.isoformat())
            publish("bb2 holiday " + now.strftime("%Y-%m-%d"))
            return
    # 장마감 처리: 15:45 이후
    while now_kst() < now_kst().replace(hour=15, minute=45, second=0) and time.time() < until - 900:
        time.sleep(30)
    now = now_kst()
    if now < now.replace(hour=15, minute=45, second=0) or os.path.exists(done(now)):
        log("장마감 처리는 다음 실행에서" if not os.path.exists(done(now)) else "오늘 장마감 처리 이미 끝남")
        return
    ok = close_mode(args)
    if ok:
        os.makedirs(os.path.dirname(done(now)), exist_ok=True)
        open(done(now), "w").write(now_kst().isoformat())
    else:
        hp = P("state", "holiday_" + now.strftime("%Y%m%d"))
        os.makedirs(os.path.dirname(hp), exist_ok=True)
        open(hp, "w").write(now.isoformat())
    publish(f"bb2 close {now.strftime('%Y-%m-%d')}" if ok else "bb2 holiday check")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", nargs="?", default="auto", choices=["auto", "close", "monitor"])
    ap.add_argument("--date")
    ap.add_argument("--synthetic", action="store_true")
    args = ap.parse_args()
    if args.mode == "close":
        ok = close_mode(args)
        if ok and not args.synthetic:
            d = pd.Timestamp(args.date) if args.date else now_kst()
            done = P("state", "close_done_" + d.strftime("%Y%m%d"))
            os.makedirs(os.path.dirname(done), exist_ok=True)
            open(done, "w").write(now_kst().isoformat())
        publish(f"bb2 close(manual) {now_kst().strftime('%Y-%m-%d %H:%M')}")
    elif args.mode == "monitor":
        monitor_mode(args, time.time() + 60 * float(os.environ.get("RUN_BUDGET_MIN", "340")))
    else:
        auto_mode(args)


if __name__ == "__main__":
    main()
