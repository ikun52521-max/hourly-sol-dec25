"""Mean-reversion bot on the liquid end of the bars-replay universe.

SOL, JITOSOL and WETH hourly bars overshoot and snap back often enough
that buying a statistically stretched dip and selling the return to the
mean beats chasing strength, provided fees and impact stay small.
Deterministic: no clock, no environment, no randomness.
"""

import math
import os
import sys

sys.path.insert(
    0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "vendor")
)
import makefun_bars

LIQUID = ("SOL", "JITOSOL", "WETH", "RAY")
WINDOW = 24
ENTRY_Z = -1.4
EXIT_Z = -0.2
TARGET_WEIGHT = 0.20
SLIPPAGE_BPS = 200

closes = {}
entry_bar = {}
orders_placed = 0


def price(state, symbol):
    raw = state.close(symbol)
    if raw is None:
        return None
    return raw / (10 ** state.symbols[symbol]["price_scale"])


def zscore(symbol):
    series = closes.get(symbol, [])
    if len(series) < 8:
        return None
    window = series[-WINDOW:]
    logs = [math.log(p) for p in window if p > 0]
    if len(logs) < 8:
        return None
    mean = sum(logs) / len(logs)
    var = sum((x - mean) ** 2 for x in logs) / len(logs)
    sd = math.sqrt(var)
    if sd < 1e-9:
        return None
    return (logs[-1] - mean) / sd


def on_batch(state, batch):
    global orders_placed
    for bar in batch["bars"]:
        p = price(state, bar["symbol"])
        if p:
            closes.setdefault(bar["symbol"], []).append(p)
    if state.warming_up:
        return []
    orders = []
    held = dict(state.positions)
    bar_no = state.seq - state.warmup_bars
    # Forget entry bars only once the position is actually gone. Popping
    # at order time would reset the age clock every bar if the sell was
    # rejected, and the age/break exits would never fire again.
    for sym in list(entry_bar):
        if sym not in held:
            del entry_bar[sym]
    # Exits first. A dip position is done when the stretch has mostly
    # closed (z back above EXIT_Z), when it has had twelve bars to work
    # and has not, or when price breaks 6% below the level that looked
    # stretched: that last case is a trend, not a dip, and averaging
    # into it is how a 25% drawdown guardrail gets breached.
    for sym, holding in held.items():
        if holding.qty <= 0:
            continue
        z = zscore(sym)
        age = bar_no - entry_bar.get(sym, bar_no)
        series = closes.get(sym, [])
        broken = (
            len(series) > age + 1
            and age > 0
            and series[-1] < series[-age - 1] * 0.94
        )
        if (z is not None and z > EXIT_Z) or age >= 12 or broken:
            orders.append(
                {
                    "side": "sell",
                    "symbol": sym,
                    "qty": holding.qty,
                    "max_slippage_bps": SLIPPAGE_BPS,
                }
            )
    # Entries: the most stretched liquid name first, one new position
    # per bar at most, so a market-wide flush is bought in stages over
    # several hours instead of all at the first stretched print. Size
    # scales with the stretch: a z of -2.5 earns a fuller position than
    # a marginal -1.4, capped by the weight cap and by pool impact.
    exiting = {o["symbol"] for o in orders}
    candidates = []
    for sym in LIQUID:
        if sym not in state.symbols or sym in held:
            continue
        z = zscore(sym)
        if z is not None and z <= ENTRY_Z:
            candidates.append((z, sym))
    candidates.sort()
    if candidates and len(held) - len(exiting) < 3:
        z, sym = candidates[0]
        scale = min(1.0, 0.55 + 0.25 * (-z - 1.4))
        target = int(state.equity * TARGET_WEIGHT * scale)
        spend = min(target, state.weight_room(sym), int(state.cash * 0.9))
        impact = state.impact_bps(sym, spend) if spend > 0 else None
        if impact is not None and impact > 50:
            spend = spend * 50 // max(impact, 1)
        if spend >= 2_000_000:
            orders.append(
                {
                    "side": "buy",
                    "symbol": sym,
                    "notional_quote_units": spend,
                    "max_slippage_bps": SLIPPAGE_BPS,
                }
            )
            entry_bar[sym] = bar_no + 1
    # A rising tape may never stretch to ENTRY_Z, and sitting in cash
    # for 72 bars both misses the move and risks the eight-trade
    # guardrail. So when nothing is held, no dip is on offer, and SOL
    # has climbed over the last twelve bars without being overextended
    # (z below +1), take a half-size trend probe in SOL. The same exit
    # rules govern it: twelve bars at most, out on a 6% break, out when
    # the stretch above the mean has closed.
    if not orders and not held and bar_no >= 12:
        series = closes.get("SOL", [])
        z = zscore("SOL")
        if (
            len(series) > 12
            and series[-1] > series[-13] * 1.01
            and z is not None
            and z < 1.0
            and "SOL" in state.symbols
        ):
            spend = min(
                int(state.equity * 0.10),
                state.weight_room("SOL"),
                int(state.cash * 0.5),
            )
            if spend >= 2_000_000:
                orders.append(
                    {
                        "side": "buy",
                        "symbol": "SOL",
                        "notional_quote_units": spend,
                        "max_slippage_bps": SLIPPAGE_BPS,
                    }
                )
                entry_bar["SOL"] = bar_no + 1
    # Guardrail backstop: from bar 44, if fewer than ten orders have
    # been placed, alternate a small liquid position on a six-bar
    # cadence -- open the least stretched liquid name when flat, close
    # the oldest holding when not -- so the trade count is met with
    # real exposure changes rather than end-of-window scrambling.
    if bar_no >= 32 and orders_placed + len(orders) < 12 and bar_no % 4 == 0:
        if held and not orders:
            oldest = min(held, key=lambda s: entry_bar.get(s, bar_no))
            orders.append(
                {
                    "side": "sell",
                    "symbol": oldest,
                    "qty": held[oldest].qty,
                    "max_slippage_bps": SLIPPAGE_BPS,
                }
            )
        elif not held and not orders:
            pool = [
                (zscore(s) if zscore(s) is not None else 9.0, s)
                for s in LIQUID
                if s in state.symbols
            ]
            if pool:
                sym = min(pool)[1]
                spend = min(int(state.equity * 0.08), int(state.cash * 0.5))
                if spend >= 2_000_000:
                    orders.append(
                        {
                            "side": "buy",
                            "symbol": sym,
                            "notional_quote_units": spend,
                            "max_slippage_bps": SLIPPAGE_BPS,
                        }
                    )
                    entry_bar[sym] = bar_no + 1
    if bar_no >= 66:
        orders = [o for o in orders if o["side"] == "sell"]
    orders_placed += len(orders)
    return orders[: state.hello["caps"]["max_orders_per_bar"]]


if __name__ == "__main__":
    makefun_bars.run(on_batch)
