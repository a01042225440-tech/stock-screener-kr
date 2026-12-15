# -*- coding: utf-8 -*-
"""포트폴리오 모의매매 엔진 — 백테스트와 2차 모의매매 장부가 같은 코드를 쓴다.

실행 가정(보수적):
  · 신호는 t일 종가로 확정, 주문은 t+1일. v2는 장 시작 전 예약 지정가(buy_limit), v1은 시가 매수.
  · 장중 확인이 1시간 간격이라고 보고, 손절가를 깨면 손절가보다 stop_slip(기본 1%) 낮은 값에 판 것으로 계산
    (단 그날 저가보다 낮게는 안 잡음). 시가가 이미 손절가 아래면 시가에 판 것으로 계산.
  · 목표가는 미리 걸어 둔 지정가 매도로 보고 목표가에 체결. 시가가 목표가 위면 시가 체결.
  · 같은 날 손절가와 목표가를 모두 건드리면 손절이 먼저 일어난 것으로 본다(불리하게).
  · 매수 당일에도 저가가 손절가 이하면 손절로 본다.
  · 비용: 매수·매도 수수료 각 0.015%, 매도 거래세 0.20%, 일반 체결 미끄러짐 0.1%.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

COST = dict(comm=0.00015, tax=0.0020, slip=0.001, stop_slip=0.01)


class Bars:
    """종목별 일봉을 numpy로 들고 날짜→행 번호를 빠르게 찾는다."""

    def __init__(self, data: dict):
        self.a, self.ix = {}, {}
        for code, df in data.items():
            self.a[code] = {k: df[k].values.astype(float) for k in ("open", "high", "low", "close")}
            self.a[code]["ma20"] = df["ma20"].values.astype(float) if "ma20" in df else df["close"].rolling(20).mean().values
            self.a[code]["ma120"] = df["ma120"].values.astype(float) if "ma120" in df else df["close"].rolling(120).mean().values
            for k in ("ma5", "ma10", "ma60"):
                if k in df:
                    self.a[code][k] = df[k].values.astype(float)
            self.ix[code] = {d: i for i, d in enumerate(df.index)}

    def get(self, code, d):
        i = self.ix.get(code, {}).get(d)
        if i is None:
            return None
        a = self.a[code]
        out = dict(open=a["open"][i], high=a["high"][i], low=a["low"][i], close=a["close"][i],
                   ma20=a["ma20"][i], ma120=a["ma120"][i])
        for k in ("ma5", "ma10", "ma60"):
            if k in a:
                out[k] = a[k][i]
        return out


def _buy_px(p, c):
    return p * (1 + c["slip"]) * (1 + c["comm"])


def _sell_net(p, c, slip=True):
    return p * (1 - (c["slip"] if slip else 0)) * (1 - c["comm"] - c["tax"])


def simulate(bars: Bars, cands_by_date: dict, days: list, capital=1_000_000, slots=3, cost=COST,
             fixed_budget=None, partial_last=False, start_state=None):
    """cands_by_date: {신호일: [plan dict...]} (rank_key 오름차순이 우선)
    days: 거래일 목록(오름차순). partial_last=True면 마지막 날은 장중(시가 체결까지만 반영).
    fixed_budget가 있으면 현금 제한 없이 신호마다 같은 금액으로 따로 거래(신호 단위 통계용)."""
    c = cost
    cash = float(capital)
    pos, closed, daily, fills = [], [], [], []
    unlimited = fixed_budget is not None

    def close_pos(p, d, px, reason, qty=None, slip=True):
        nonlocal cash
        q = p["qty"] if qty is None else qty
        if q <= 0:
            return
        net = _sell_net(px, c, slip) * q
        cash += net
        p["proceeds"] += net
        p["qty"] -= q
        p["legs"].append(dict(date=d, side="매도", px=px, qty=q, reason=reason))
        fills.append(dict(date=d, code=p["code"], name=p["name"], side="매도", px=px, qty=q, reason=reason))
        if p["qty"] == 0:
            p["reserved"] = 0.0  # 예약분은 현금에서 빼지 않고 표시만 했으므로 그냥 해제
            p["exit_date"], p["exit_reason"] = d, reason
            p["pnl"] = p["proceeds"] - p["cost"]
            p["ret"] = p["pnl"] / p["cost"] * 100 if p["cost"] else 0.0
            closed.append(p)
            pos.remove(p)

    def intraday(p, d, b, first):
        """장중 처리. 반환 True면 청산 완료"""
        nonlocal cash
        o, h, l = b["open"], b["high"], b["low"]
        stop = p["stop"]
        if p["plan"].get("t1") is None and p["sys"] == "v1":  # v1: 목표 없으면 추적 손절
            stop = max(stop, p["hi"] - p["risk"])
        t1 = p["plan"].get("t1")
        t2 = p["plan"].get("t2")
        # 1) 시가 갭
        if not first and o <= stop:
            close_pos(p, d, o, "손절(시가가 손절가 아래)")
            return True
        if not first and t1 and not p["half_done"] and o >= t1:
            if p["plan"]["half_at_t1"]:
                q = p["qty"] // 2 if p["qty"] >= 2 else p["qty"]
                close_pos(p, d, o, "1차 목표(시가 갭)", q, slip=False)
                p["half_done"] = True
                p["stop"] = max(p["stop"], p["avg"])
                if p["qty"] == 0:
                    return True
                if t2 and o >= t2:
                    close_pos(p, d, o, "2차 목표(시가 갭)", slip=False)
                    return True
            else:
                close_pos(p, d, o, "목표 도달(시가 갭)", slip=False)
                return True
        # 2) v1 2차 분할 지정가
        lim = p.get("lim")
        if lim and not p.get("lim_filled") and l <= lim and not (t1 and h >= t1 and l > stop):
            fill = min(o, lim) if not first else lim
            q2 = p["q2"]
            if q2 > 0:
                cost2 = _buy_px(fill, c) * q2
                cash -= cost2
                p["reserved"] = 0.0
                p["cost"] += cost2
                p["avg"] = (p["avg"] * p["qty"] + fill * q2) / (p["qty"] + q2)
                p["qty"] += q2
                p["legs"].append(dict(date=d, side="매수", px=fill, qty=q2, reason="2차 분할"))
                fills.append(dict(date=d, code=p["code"], name=p["name"], side="매수", px=fill, qty=q2, reason="2차 분할"))
            p["lim_filled"] = True
        # 3) 손절
        if l <= stop:
            px = max(l, stop * (1 - c["stop_slip"]))
            close_pos(p, d, px, "손절가 이탈" if stop < p["avg"] * 0.999 else "본전 손절(1차 익절 후)", slip=False)
            return True
        # 4) 목표
        if t1 and not p["half_done"] and h >= t1:
            if p["plan"]["half_at_t1"]:
                q = p["qty"] // 2 if p["qty"] >= 2 else p["qty"]
                close_pos(p, d, t1, "1차 목표 절반 매도", q, slip=False)
                p["half_done"] = True
                p["stop"] = max(p["stop"], p["avg"])
                if p["qty"] == 0:
                    return True
            else:
                close_pos(p, d, t1, "목표 도달", slip=False)
                return True
        if t2 and p["half_done"] and h >= t2:
            close_pos(p, d, t2, "2차 목표 매도", slip=False)
            return True
        return False

    def end_of_day(p, d, b):
        p["hi"] = max(p["hi"], b["high"])
        p["held"] += 1
        p["last"] = b["close"]
        pl = p["plan"]
        em = pl.get("exit_ma", "ma20")
        mv_ = b.get(em, float("nan"))
        if pl.get("ma_exit") and pl.get("exit_dir", "below") == "below" and mv_ == mv_ and b["close"] < mv_:
            p["pending"] = f"{em[2:]}일선 아래 마감 → 다음 날 시가 정리"
        elif pl.get("ma_exit") and pl.get("exit_dir") == "above" and mv_ == mv_ and b["close"] > mv_:
            p["pending"] = f"{em[2:]}일선 위 마감(반등) → 다음 날 시가 매도"
        elif pl.get("max_hold") and p["held"] >= pl["max_hold"]:
            p["pending"] = f"보유 {pl['max_hold']}거래일 기한 → 다음 날 시가 정리"
        elif pl.get("weak_ma120") and p["hi"] < p["avg"] + 0.5 * p["risk"] and b["low"] <= b["ma120"]:
            close_pos(p, d, b["close"], "힘없는 돌파 120선 터치(종가 정리)")

    if start_state:
        cash, pos, closed = start_state["cash"], start_state["pos"], start_state["closed"]

    for di, d in enumerate(days):
        last_partial = partial_last and di == len(days) - 1
        # A) 시가 처리: 예약 청산
        for p in list(pos):
            b = bars.get(p["code"], d)
            if b is None:
                continue
            if p.get("pending"):
                close_pos(p, d, b["open"], p["pending"])
        # B) 신규 매수(전 거래일 신호)
        if di > 0:
            sd = days[di - 1]
            cl = sorted(cands_by_date.get(sd, []), key=lambda x: x["rank_key"])
            for r in cl:
                if not unlimited and len(pos) >= slots:
                    break
                if any(p["code"] == r["code"] for p in pos):
                    continue
                b = bars.get(r["code"], d)
                if b is None:
                    continue
                o, l = b["open"], b["low"]
                lim = r.get("buy_limit")
                if lim:  # v2 예약 지정가
                    if o <= lim:
                        fill = o
                    elif not last_partial and l <= lim:
                        fill = lim
                    else:
                        continue
                    if fill <= r["stop"] and o <= r["stop"]:
                        continue  # 시가부터 손절가 아래 → 주문 취소로 본다
                else:  # v1 시가 매수
                    fill = o
                    if o <= r["stop"] or (r.get("t1") and o >= r["t1"]):
                        continue
                if unlimited:
                    budget = fixed_budget
                else:
                    free = cash - sum(p.get("reserved", 0.0) for p in pos)
                    budget = free / (slots - len(pos))
                ref = lim or o
                split = bool(r.get("split_mid"))
                if split:
                    half = budget * 0.5
                    if ref > half:
                        q1, q2, lim2 = int(budget // _buy_px(ref, c)), 0, None
                    else:
                        q1 = int(half // _buy_px(ref, c))
                        lim2 = float(round(fill - (fill - r["stop"]) * 0.5))
                        q2 = int((budget - q1 * _buy_px(fill, c)) // _buy_px(lim2, c)) if lim2 > 0 else 0
                else:
                    q1, q2, lim2 = int(budget // _buy_px(ref, c)), 0, None
                if r.get("qty"):  # 보고서에 적은 수량 그대로(현금이 모자라면 살 수 있는 만큼)
                    q1 = min(int(r["qty"]), int(max(cash, 0) // _buy_px(fill, c))) if not unlimited else int(r["qty"])
                if q1 <= 0:
                    continue
                cost1 = _buy_px(fill, c) * q1
                if not unlimited and cost1 > cash + 1e-6:
                    continue
                cash -= cost1
                reserved = _buy_px(lim2, c) * q2 if lim2 else 0.0
                p = dict(sys=r["sys"], code=r["code"], name=r["name"], signal=r.get("signal"),
                         signal_date=sd, buy_date=d, qty=q1, cost=cost1, avg=fill, proceeds=0.0,
                         stop=r["stop"], plan=r, half_done=False, hi=b["high"] if not last_partial else fill,
                         risk=fill - r["stop"], held=0, last=fill, legs=[dict(date=d, side="매수", px=fill, qty=q1, reason="1차 매수")],
                         lim=lim2, q2=q2, lim_filled=False, reserved=reserved, pending=None)
                fills.append(dict(date=d, code=p["code"], name=p["name"], side="매수", px=fill, qty=q1, reason="신규 매수"))
                pos.append(p)
                if last_partial:
                    continue
                if not intraday(p, d, b, first=True):
                    end_of_day(p, d, b)
        if last_partial:
            break
        # C) 기존 보유 장중·종가 처리
        for p in list(pos):
            if p["buy_date"] == d:
                continue
            b = bars.get(p["code"], d)
            if b is None:
                continue
            p["pending"] = None
            if not intraday(p, d, b, first=False):
                if p in pos:
                    end_of_day(p, d, b)
        if not unlimited:
            mv = sum(_sell_net(p["last"], c) * p["qty"] for p in pos)
            res = sum(p.get("reserved", 0.0) for p in pos)
            daily.append(dict(date=d, cash=cash, reserved=res, mv=mv, equity=cash + mv, n=len(pos)))

    return dict(closed=closed, open=pos, daily=daily, fills=fills, cash=cash)


def stats(res, capital=1_000_000, start=None, end=None):
    cl = [t for t in res["closed"] if (start is None or t["buy_date"] >= start) and (end is None or t["buy_date"] <= end)]
    n = len(cl)
    out = dict(trades=n)
    if n:
        rets = np.array([t["ret"] for t in cl])
        wins = rets[rets > 0]
        loss = rets[rets <= 0]
        gp = sum(t["pnl"] for t in cl if t["pnl"] > 0)
        gl = -sum(t["pnl"] for t in cl if t["pnl"] <= 0)
        out.update(win_rate=len(wins) / n * 100, avg_ret=float(rets.mean()), med_ret=float(np.median(rets)),
                   avg_win=float(wins.mean()) if len(wins) else 0.0, avg_loss=float(loss.mean()) if len(loss) else 0.0,
                   profit_factor=(gp / gl) if gl > 0 else float("inf"),
                   avg_hold=float(np.mean([(pd.Timestamp(t["exit_date"]) - pd.Timestamp(t["buy_date"])).days for t in cl])))
    dl = [x for x in res.get("daily", []) if (start is None or x["date"] >= start) and (end is None or x["date"] <= end)]
    if dl:
        eq = np.array([x["equity"] for x in dl])
        base = eq[0] if start is not None else capital
        peak = np.maximum.accumulate(np.concatenate([[base], eq]))
        mdd = float(((np.concatenate([[base], eq]) / peak) - 1).min() * 100)
        yrs = max((pd.Timestamp(dl[-1]["date"]) - pd.Timestamp(dl[0]["date"])).days / 365.25, 1e-9)
        tot = eq[-1] / base - 1
        out.update(total_ret=tot * 100, cagr=((1 + tot) ** (1 / yrs) - 1) * 100 if tot > -1 else -100.0, mdd=mdd,
                   exposure=float(np.mean([x["n"] > 0 for x in dl]) * 100))
    return out
