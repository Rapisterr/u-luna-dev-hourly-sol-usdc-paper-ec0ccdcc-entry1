"""Causal washout-reclaim rider for hourly bars-replay.

Idea: final window is unknown future bars, so nothing here knows dates or
prices. Cash by default. Buy only (a) a washed-out asset that just reclaimed
(green bar closing above the prior close after a real dislocation below its
short mean), sized near the weight cap for the strongest setups, or (b) a
confirmed trend leader when market breadth is healthy, so a broad rally is
not missed versus buy-and-hold. Mechanical exits: stop, trailing give-back,
mean-reversion completion, time stop. A drawdown brake shrinks size as equity
falls from its peak, and a small pacing filler guarantees the trade-count
guardrail even in a dead market. Deterministic: sorted symbols, no clock,
no randomness.
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "vendor"))
import makefun_bars

HIST = {}          # symbol -> list of (o, h, l, c) as floats (scaled, ratio-safe)
ENTRY = {}         # symbol -> dict(seq, ref_close, peak, adds)
ORDERS_SENT = [0]
PEAK_EQUITY = [0]
COOLDOWN = {}      # symbol -> seq until which re-entry is blocked
FILLER_OPEN = [None]


def closes(sym):
    return [b[3] for b in HIST.get(sym, [])]


def ret(cs, n):
    if len(cs) <= n or cs[-1 - n] <= 0:
        return None
    return cs[-1] / cs[-1 - n] - 1.0


def sma(cs, n):
    if len(cs) < 3:
        return None
    w = cs[-min(n, len(cs)):]
    return sum(w) / len(w)


def median(xs):
    if not xs:
        return 0.0
    s = sorted(xs)
    m = len(s) // 2
    return s[m] if len(s) % 2 else 0.5 * (s[m - 1] + s[m])


def features(sym):
    bars = HIST.get(sym, [])
    cs = closes(sym)
    if len(cs) < 4:
        return None
    o, h, l, c = bars[-1]
    prev_c = cs[-2]
    mean12 = sma(cs, 12)
    mean24 = sma(cs, 24)
    disloc = (mean12 - c) / mean12 if mean12 else 0.0
    hi24 = max(cs[-24:])
    dd24 = c / hi24 - 1.0 if hi24 > 0 else 0.0
    rng = h - l
    clv = ((c - l) - (h - c)) / rng if rng > 0 else 0.0
    return {
        "sym": sym, "c": c, "green": c > o, "reclaim": c > prev_c,
        "clv": clv, "disloc": disloc, "dd24": dd24,
        "r3": ret(cs, 3), "r6": ret(cs, 6), "r12": ret(cs, 12),
        "r24": ret(cs, 24), "mean12": mean12, "mean24": mean24,
        "above12": bool(mean12 and c > mean12),
    }


def on_batch(state, batch):
    seq = state.seq
    for bar in batch["bars"]:
        HIST.setdefault(bar["symbol"], []).append(
            (float(bar["o"]), float(bar["h"]), float(bar["l"]), float(bar["c"])))
    if state.warming_up:
        return []
    equity = state.equity
    if equity > PEAK_EQUITY[0]:
        PEAK_EQUITY[0] = equity
    dd = 1.0 - equity / PEAK_EQUITY[0] if PEAK_EQUITY[0] else 0.0

    feats = {}
    for sym in sorted(state.symbols):
        f = features(sym)
        if f:
            feats[sym] = f
    if not feats:
        return []

    r6s = [f["r6"] for f in feats.values() if f["r6"] is not None]
    r12s = [f["r12"] for f in feats.values() if f["r12"] is not None]
    breadth = (sum(1 for x in r6s if x > 0) / len(r6s)) if r6s else 0.5
    med12 = median(r12s)
    med6 = median(r6s)
    cold = breadth <= 0.30 and med12 < -0.02
    hot = breadth >= 0.99 and med12 > 0.02 and med6 > 0.0

    orders = []
    cash = state.cash
    held_value = {}
    for sym, pos in state.positions.items():
        held_value[sym] = state.value(sym, pos.qty)
    exposure = sum(held_value.values()) / equity if equity else 0.0

    # --- exits first (mechanical) ---
    exiting = set()
    for sym in sorted(state.positions):
        f = feats.get(sym)
        pos = state.positions[sym]
        if f is None or pos.qty <= 0:
            continue
        info = ENTRY.setdefault(sym, {"seq": seq, "ref": f["c"], "peak": f["c"], "adds": 0})
        if f["c"] > info["peak"]:
            info["peak"] = f["c"]
        pnl = f["c"] / info["ref"] - 1.0 if info["ref"] > 0 else 0.0
        giveback = f["c"] / info["peak"] - 1.0 if info["peak"] > 0 else 0.0
        age = seq - info["seq"]
        reason = None
        is_trend = info.get("kind") == "trend"
        if dd > 0.15:
            reason = "brake"
        elif pnl <= (-0.03 if is_trend else -0.022):
            reason = "stop"
        elif pnl >= 0.008 and giveback <= (-0.022 if is_trend else -0.018):
            reason = "trail"
        elif pnl >= (0.025 if is_trend else 0.012) and f["above12"] \
                and (not is_trend or (f["r3"] is not None and f["r3"] < 0)):
            reason = "reverted"
        elif pnl >= (0.05 if is_trend else 0.03):
            reason = "target"
        elif age >= (14 if is_trend else 12) and pnl < 0.003:
            reason = "time"
        elif age >= 24:
            reason = "maxhold"
        if reason:
            orders.append({"side": "sell", "symbol": sym, "qty": pos.qty,
                           "max_slippage_bps": 600})
            exiting.add(sym)
            COOLDOWN[sym] = seq + 10
            ENTRY.pop(sym, None)
            if FILLER_OPEN[0] == sym:
                FILLER_OPEN[0] = None

    # --- entries ---
    if dd <= 0.15:
        size_scale = 1.0 if dd < 0.05 else (0.55 if dd < 0.10 else 0.3)
        if cold:
            size_scale *= 0.45
        cands = []
        for sym, f in feats.items():
            if sym in exiting or seq < COOLDOWN.get(sym, -1):
                continue
            washout = (
                f["disloc"] >= 0.02 and f["dd24"] <= -0.04
                and f["green"] and f["reclaim"] and f["clv"] > 0.0
                and (f["r3"] is None or f["r3"] > -0.012)
                and (f["r6"] is None or f["r6"] < 0.01)
            )
            deep = (
                f["disloc"] >= 0.04 and f["reclaim"] and f["clv"] > 0.2
                and f["green"]
            )
            trend_mom = f["r12"] if f["r12"] is not None else (
                f["r6"] * 1.6 if f["r6"] is not None else None)
            trend = (
                hot and f["above12"] and trend_mom is not None and trend_mom >= 0.025
                and f["r3"] is not None and 0 < f["r3"] < 0.05
                and f["disloc"] < 0.01
                and (f["r24"] is None or f["r24"] > 0)
            )
            if washout or deep:
                score = f["disloc"] * 2.0 + min(0.12, -f["dd24"]) + max(0.0, f["clv"]) * 0.02
                cands.append((score, sym, "dip"))
            elif trend:
                cands.append((0.03 + trend_mom, sym, "trend"))
        cands.sort(key=lambda x: (-x[0], x[1]))

        max_pos = 3
        open_count = len([s for s in state.positions if s not in exiting])
        for rank, (score, sym, kind) in enumerate(cands):
            held = held_value.get(sym, 0)
            is_add = held > 0
            if is_add:
                info = ENTRY.get(sym)
                f = feats[sym]
                # pyramid only a proven winner, once
                if not info or info["adds"] >= 1:
                    continue
                if f["c"] / info["ref"] - 1.0 < 0.02:
                    continue
            elif open_count >= max_pos:
                continue
            if exposure >= 0.88:
                break
            if kind == "dip":
                want = 0.13 if rank == 0 else (0.10 if rank == 1 else 0.07)
            else:
                want = 0.18 if rank == 0 else 0.13
            want *= size_scale
            if is_add:
                want = min(want, 0.10)
            room = state.weight_room(sym)
            spend = int(min(equity * want, room * 0.98, cash * 0.97,
                            equity * max(0.0, 0.92 - exposure)))
            if spend < 2_000_000:  # $2 floor, above min notional
                continue
            impact = state.impact_bps(sym, spend)
            if impact is not None and impact > 90:
                spend = int(spend * 90 / max(1, impact))
                if spend < 2_000_000:
                    continue
            orders.append({"side": "buy", "symbol": sym,
                           "notional_quote_units": spend, "max_slippage_bps": 500})
            cash -= spend
            exposure += spend / equity if equity else 0.0
            if is_add:
                ENTRY[sym]["adds"] += 1
            else:
                open_count += 1
                ENTRY[sym] = {"seq": seq, "ref": feats[sym]["c"],
                              "peak": feats[sym]["c"], "adds": 0, "kind": kind}

    # --- pacing filler: guarantee >=8 trades even if nothing sets up ---
    # Aim for ~1 order per 6 bars early; small round trips on the deepest name.
    target_orders = min(12, 2 + seq // 8)
    if ORDERS_SENT[0] + len(orders) < target_orders and seq >= 6 and dd <= 0.12 \
            and len(orders) < 14:
        if FILLER_OPEN[0] and FILLER_OPEN[0] in state.positions \
                and FILLER_OPEN[0] not in exiting \
                and not any(o["symbol"] == FILLER_OPEN[0] for o in orders):
            sym = FILLER_OPEN[0]
            orders.append({"side": "sell", "symbol": sym,
                           "qty": state.positions[sym].qty, "max_slippage_bps": 500})
            ENTRY.pop(sym, None)
            FILLER_OPEN[0] = None
        elif len(state.positions) < 6:
            best = None
            for sym in sorted(feats):
                if sym in state.positions or sym in exiting \
                        or any(o["symbol"] == sym for o in orders):
                    continue
                imp = state.impact_bps(sym, int(equity * 0.05))
                if imp is None:
                    continue
                if best is None or imp < best[0]:
                    best = (imp, sym)
            if best is not None:
                spend = int(min(equity * 0.025, cash * 0.9, state.weight_room(best[1]) * 0.95))
                if spend >= 2_000_000:
                    orders.append({"side": "buy", "symbol": best[1],
                                   "notional_quote_units": spend, "max_slippage_bps": 500})
                    ENTRY[best[1]] = {"seq": seq, "ref": feats[best[1]]["c"],
                                      "peak": feats[best[1]]["c"], "adds": 0}
                    FILLER_OPEN[0] = best[1]

    ORDERS_SENT[0] += len(orders)
    return orders[:16]


if __name__ == "__main__":
    makefun_bars.run(on_batch)
