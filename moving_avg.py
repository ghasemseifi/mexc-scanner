# moving_avg.py
import json
import os
import sys
import time
import argparse
import pandas as pd
import numpy as np
import mplfinance as mpf
import matplotlib.pyplot as plt
import requests
try:
    from telegram_notifier import notify_signal as _tg_notify
except Exception:
    _tg_notify = None

from mexc_api import (
    fetch_ohlcv,
    fetch_ohlcv_range,
    resolve_symbol,
    get_markets,
    get_swap_symbols,
    get_swap_symbols_ranked,
    classify_swap_symbol,
)

_TRADE_WINDOW_ROOT = None
plt.rcParams["timezone"] = "Europe/Istanbul"
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MARKET_CAP_CACHE_PATH = os.path.join(BASE_DIR, "market_cap_cache.json")
MARKET_CAP_CACHE_TTL = 12 * 60 * 60

MARKET_CAP_RANGES = {
    "large": (10_000_000_000, None),
    "mid": (1_000_000_000, 10_000_000_000),
    "small_mid": (500_000_000, 1_000_000_000),
}


def ema(series, span):
    return series.ewm(span=span, adjust=False).mean()


def dema(series, span):
    e = ema(series, span)
    return 2 * e - ema(e, span)


def smma(series, span):
    # Smoothed Moving Average (RMA-like)
    return series.ewm(alpha=1 / span, adjust=False).mean()


def fmt(val):
    return f"{val:,.1f}" if pd.notna(val) else "na"


def analyze_candle(open_, high, low, close):
    body = abs(close - open_)
    candle_range = high - low

    if candle_range == 0:
        return {
            "is_full_body": False,
            "strength_percent": 0,
            "type": None,
            "ratio": 0,
            "upper_shadow": 0,
            "lower_shadow": 0,
        }

    upper_shadow = high - max(open_, close)
    lower_shadow = min(open_, close) - low

    ratio = body / candle_range

    if ratio >= 0.9:
        strength = 100
    elif ratio >= 0.8:
        strength = 80
    elif ratio >= 0.7:
        strength = 60
    elif ratio >= 0.5:
        strength = 40
    else:
        strength = 20

    candle_type = "bullish" if close > open_ else "bearish"
    is_full_body = ratio >= 0.7

    return {
        "is_full_body": is_full_body,
        "strength_percent": strength,
        "type": candle_type,
        "ratio": round(ratio, 3),
        "upper_shadow": round(upper_shadow, 4),
        "lower_shadow": round(lower_shadow, 4),
    }


def compute_indicators(df):
    close = df["close"]
    df["ema_27"] = ema(close, 27)
    df["ema_67"] = ema(close, 67)
    df["dema_264"] = dema(close, 264)
    df["ema_130"] = ema(close, 130)
    df["smma_34"] = smma(close, 34)
    df["ema_264"] = ema(close, 264)
    return df


def build_style():
    mc = mpf.make_marketcolors(
        up="#00c087", down="#f6465d", wick="inherit", edge="inherit", volume="inherit"
    )
    s = mpf.make_mpf_style(
        base_mpf_style="nightclouds",
        marketcolors=mc,
        facecolor="#000000",
        edgecolor="#000000",
        figcolor="#000000",
        gridcolor="#111111",
        rc={
            "axes.labelcolor": "#aaaaaa",
            "xtick.color": "#888888",
            "ytick.color": "#888888",
        },
    )
    return s


def build_addplots(
    df,
    cross_up=None,
    cross_down=None,
    stars=None,
    entry_long_l1=None,
    entry_short_l1=None,
    entry_long_l2=None,
    entry_short_l2=None,
    exit_marks=None,
    entry_white_short=None,
    exit_white_tp=None,
    exit_white_sl=None,
    elliott_long=None,
    elliott_short=None,
    elliott_pre_long=None,
    elliott_pre_short=None,
):
    COLORS = {
        "ema_27": "#b000ff",   # purple
        "ema_67": "#ffd400",   # yellow
        "dema_264": "#8e8e8e", # gray
        "ema_130": "#ff3b30",  # red
        "smma_34": "#ffd400",  # yellow
        "ema_264": "#ffffff",  # white
        "cross_up": "#00c087", # green
        "cross_dn": "#f6465d", # red
        "star": "#ffd400",     # yellow star
        "entry_long_l1": "#00c087",
        "entry_short_l1": "#f6465d",
        "entry_long_l2": "#00bcd4",
        "entry_short_l2": "#ffb74d",
        "exit": "#ffffff",
        "entry_white_short": "#f6465d",
        "exit_white_tp": "#00c087",
        "exit_white_sl": "#ffffff",
        "elliott_long": "#00c087",
        "elliott_short": "#f6465d",
        "elliott_pre_long": "#00bcd4",
        "elliott_pre_short": "#ffb74d",
    }

    addplots = [
        mpf.make_addplot(df["ema_27"], color=COLORS["ema_27"], width=1.2),
        mpf.make_addplot(df["ema_67"], color=COLORS["ema_67"], width=1.0),
        mpf.make_addplot(df["dema_264"], color=COLORS["dema_264"], width=1.0),
        mpf.make_addplot(df["ema_130"], color=COLORS["ema_130"], width=1.0),
        mpf.make_addplot(df["smma_34"], color=COLORS["smma_34"], width=1.0),
        mpf.make_addplot(df["ema_264"], color=COLORS["ema_264"], width=1.2),
    ]

    if cross_up is not None and len(cross_up.dropna()) > 0:
        addplots.append(
            mpf.make_addplot(
                cross_up,
                type="scatter",
                marker="^",
                markersize=80,
                color=COLORS["cross_up"],
            )
        )

    if cross_down is not None and len(cross_down.dropna()) > 0:
        addplots.append(
            mpf.make_addplot(
                cross_down,
                type="scatter",
                marker="v",
                markersize=80,
                color=COLORS["cross_dn"],
            )
        )

    if stars is not None and len(stars.dropna()) > 0:
        addplots.append(
            mpf.make_addplot(
                stars,
                type="scatter",
                marker="*",
                markersize=120,
                color=COLORS["star"],
            )
        )

    if entry_long_l1 is not None and len(entry_long_l1.dropna()) > 0:
        addplots.append(
            mpf.make_addplot(
                entry_long_l1,
                type="scatter",
                marker="^",
                markersize=110,
                color=COLORS["entry_long_l1"],
            )
        )

    if entry_short_l1 is not None and len(entry_short_l1.dropna()) > 0:
        addplots.append(
            mpf.make_addplot(
                entry_short_l1,
                type="scatter",
                marker="v",
                markersize=110,
                color=COLORS["entry_short_l1"],
            )
        )

    if entry_long_l2 is not None and len(entry_long_l2.dropna()) > 0:
        addplots.append(
            mpf.make_addplot(
                entry_long_l2,
                type="scatter",
                marker="^",
                markersize=90,
                color=COLORS["entry_long_l2"],
            )
        )

    if entry_short_l2 is not None and len(entry_short_l2.dropna()) > 0:
        addplots.append(
            mpf.make_addplot(
                entry_short_l2,
                type="scatter",
                marker="v",
                markersize=90,
                color=COLORS["entry_short_l2"],
            )
        )

    if exit_marks is not None and len(exit_marks.dropna()) > 0:
        addplots.append(
            mpf.make_addplot(
                exit_marks,
                type="scatter",
                marker="x",
                markersize=80,
                color=COLORS["exit"],
            )
        )

    if entry_white_short is not None and len(entry_white_short.dropna()) > 0:
        addplots.append(
            mpf.make_addplot(
                entry_white_short,
                type="scatter",
                marker="v",
                markersize=120,
                color=COLORS["entry_white_short"],
            )
        )

    if exit_white_tp is not None and len(exit_white_tp.dropna()) > 0:
        addplots.append(
            mpf.make_addplot(
                exit_white_tp,
                type="scatter",
                marker="^",
                markersize=110,
                color=COLORS["exit_white_tp"],
            )
        )

    if exit_white_sl is not None and len(exit_white_sl.dropna()) > 0:
        addplots.append(
            mpf.make_addplot(
                exit_white_sl,
                type="scatter",
                marker="x",
                markersize=100,
                color=COLORS["exit_white_sl"],
            )
        )

    if elliott_long is not None and len(elliott_long.dropna()) > 0:
        addplots.append(
            mpf.make_addplot(
                elliott_long,
                type="scatter",
                marker="^",
                markersize=120,
                color=COLORS["elliott_long"],
            )
        )

    if elliott_short is not None and len(elliott_short.dropna()) > 0:
        addplots.append(
            mpf.make_addplot(
                elliott_short,
                type="scatter",
                marker="v",
                markersize=120,
                color=COLORS["elliott_short"],
            )
        )

    if elliott_pre_long is not None and len(elliott_pre_long.dropna()) > 0:
        addplots.append(
            mpf.make_addplot(
                elliott_pre_long,
                type="scatter",
                marker="o",
                markersize=90,
                color=COLORS["elliott_pre_long"],
            )
        )

    if elliott_pre_short is not None and len(elliott_pre_short.dropna()) > 0:
        addplots.append(
            mpf.make_addplot(
                elliott_pre_short,
                type="scatter",
                marker="o",
                markersize=90,
                color=COLORS["elliott_pre_short"],
            )
        )

    return addplots


def draw_overlay(ax, last_row):
    COLORS = {
        "label": "#9e9e9e",
        "val1": "#b000ff",
        "val2": "#4fa3ff",
        "dema_264": "#8e8e8e",
        "ema_130": "#ff3b30",
        "smma_34": "#ffd400",
        "ema_264": "#ffffff",
    }

    v_ema27 = fmt(last_row["ema_27"])
    v_ema67 = fmt(last_row["ema_67"])
    v_dema264 = fmt(last_row["dema_264"])
    v_ema130 = fmt(last_row["ema_130"])
    v_smma34 = fmt(last_row["smma_34"])
    v_ema264 = fmt(last_row["ema_264"])

    x0 = 0.01
    y0 = 0.94
    line_h = 0.045

    ax.text(x0, y0, "EMA Cross 27 67", transform=ax.transAxes, va="top",
            ha="left", color=COLORS["label"], fontsize=10)
    ax.text(x0 + 0.22, y0, v_ema27, transform=ax.transAxes, va="top",
            ha="left", color=COLORS["val1"], fontsize=10)
    ax.text(x0 + 0.30, y0, v_ema67, transform=ax.transAxes, va="top",
            ha="left", color=COLORS["val2"], fontsize=10)

    ax.text(x0, y0 - line_h, "DEMA 264", transform=ax.transAxes, va="top",
            ha="left", color=COLORS["label"], fontsize=10)
    ax.text(x0 + 0.18, y0 - line_h, v_dema264, transform=ax.transAxes, va="top",
            ha="left", color=COLORS["dema_264"], fontsize=10)

    ax.text(x0, y0 - 2 * line_h, "EMA 130 close 0", transform=ax.transAxes, va="top",
            ha="left", color=COLORS["label"], fontsize=10)
    ax.text(x0 + 0.28, y0 - 2 * line_h, v_ema130, transform=ax.transAxes, va="top",
            ha="left", color=COLORS["ema_130"], fontsize=10)

    ax.text(x0, y0 - 3 * line_h, "SMMA 34 close", transform=ax.transAxes, va="top",
            ha="left", color=COLORS["label"], fontsize=10)
    ax.text(x0 + 0.25, y0 - 3 * line_h, v_smma34, transform=ax.transAxes, va="top",
            ha="left", color=COLORS["smma_34"], fontsize=10)

    ax.text(x0, y0 - 4 * line_h, "EMA 264 close 0", transform=ax.transAxes, va="top",
            ha="left", color=COLORS["label"], fontsize=10)
    ax.text(x0 + 0.28, y0 - 4 * line_h, v_ema264, transform=ax.transAxes, va="top",
            ha="left", color=COLORS["ema_264"], fontsize=10)


def draw_stats(ax, success, total):
    rate = (success / total * 100) if total else 0
    text = f"Stars: {success} / Crosses: {total}  |  Success: {rate:.1f}%"
    ax.text(
        0.99,
        0.99,
        text,
        transform=ax.transAxes,
        ha="right",
        va="top",
        color="#cccccc",
        fontsize=10,
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#000000", edgecolor="#333333"),
    )


def draw_trade_list(ax, trades, max_lines=10):
    if ax is None:
        return
    lines = []
    if not trades:
        lines.append("No trades")
    else:
        lines.append("Trades (entry -> exit | P/L%)")
        view = trades[-max_lines:]
        for t in view:
            e_ts = t["entry_time"].strftime("%m-%d %H:%M")
            x_ts = t["exit_time"].strftime("%m-%d %H:%M")
            side = t["side"]
            pnl = t["pnl_pct"]
            reason = t.get("reason")
            suffix = f" | {reason}" if reason else ""
            lines.append(
                f"{side} {e_ts} @{t['entry_price']:.2f} -> {x_ts} @{t['exit_price']:.2f} | {pnl:+.2f}%{suffix}"
            )
        if len(trades) > max_lines:
            lines.append(f"... {len(trades) - max_lines} more")

    text = "\n".join(lines)
    ax.text(
        0.01,
        0.50,
        text,
        transform=ax.transAxes,
        ha="left",
        va="top",
        color="#cccccc",
        fontsize=8,
        family="monospace",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#000000", edgecolor="#333333"),
    )


def show_trades_window(trades, title="White MA Trades"):
    if not trades:
        return
    try:
        import tkinter as tk
    except Exception:
        print("Warning: tkinter not available; copyable list disabled.")
        return

    global _TRADE_WINDOW_ROOT
    if _TRADE_WINDOW_ROOT is None:
        _TRADE_WINDOW_ROOT = tk.Tk()
        _TRADE_WINDOW_ROOT.withdraw()

    win = tk.Toplevel(_TRADE_WINDOW_ROOT)
    win.title(title)
    win.geometry("700x420")

    frame = tk.Frame(win)
    frame.pack(fill=tk.BOTH, expand=True)

    yscroll = tk.Scrollbar(frame)
    yscroll.pack(side=tk.RIGHT, fill=tk.Y)
    xscroll = tk.Scrollbar(frame, orient="horizontal")
    xscroll.pack(side=tk.BOTTOM, fill=tk.X)

    text = tk.Text(
        frame,
        wrap="none",
        yscrollcommand=yscroll.set,
        xscrollcommand=xscroll.set,
        font=("Consolas", 10),
    )
    text.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
    yscroll.config(command=text.yview)
    xscroll.config(command=text.xview)

    lines = []
    lines.append("Trades (copy/paste enabled):")
    for i, t in enumerate(trades, 1):
        e_ts = t["entry_time"].strftime("%Y-%m-%d %H:%M")
        x_ts = t["exit_time"].strftime("%Y-%m-%d %H:%M")
        lines.append(
            f"{i}. {t['side']} {e_ts} @{t['entry_price']:.4f} -> "
            f"{x_ts} @{t['exit_price']:.4f} | {t['pnl_pct']:+.2f}% | {t.get('reason','')}"
        )

    text.insert("1.0", "\n".join(lines))
    text.focus_set()

    def copy_all():
        win.clipboard_clear()
        win.clipboard_append(text.get("1.0", "end-1c"))

    btn = tk.Button(win, text="Copy all", command=copy_all)
    btn.pack(pady=4)

    win.update_idletasks()


def compute_trade_summary(trades, open_pos, last_price):
    equity = 1.0
    for t in trades:
        equity *= (1 + t["pnl_pct"] / 100)

    closed_pct = (equity - 1) * 100
    open_pct = None
    total_pct = closed_pct

    if open_pos and last_price:
        if open_pos["side"] == "LONG":
            open_pct = (last_price / open_pos["entry_price"] - 1) * 100
        else:
            open_pct = (open_pos["entry_price"] / last_price - 1) * 100
        total_pct = (equity * (1 + open_pct / 100) - 1) * 100

    return closed_pct, open_pct, total_pct


def draw_summary_box(ax, text):
    if ax is None:
        return
    ax.text(
        0.99,
        0.02,
        text,
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        color="#cccccc",
        fontsize=9,
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#000000", edgecolor="#333333"),
    )


def detect_crosses(df):
    diff = df["ema_27"] - df["ema_67"]
    sign = diff.apply(lambda x: 1 if x > 0 else (-1 if x < 0 else 0))
    cross_idx = sign.ne(sign.shift(1)) & sign.ne(0)
    return df.index[cross_idx]


def split_crosses(df):
    diff = df["ema_27"] - df["ema_67"]
    sign = diff.apply(lambda x: 1 if x > 0 else (-1 if x < 0 else 0))
    cross_idx = sign.ne(sign.shift(1)) & sign.ne(0)

    up = pd.Series(index=df.index, dtype=float)
    down = pd.Series(index=df.index, dtype=float)
    for ts in df.index[cross_idx]:
        if df.loc[ts, "ema_27"] > df.loc[ts, "ema_67"]:
            up.loc[ts] = df.loc[ts, "close"]
        else:
            down.loc[ts] = df.loc[ts, "close"]

    return up, down


def detect_cluster_signals(df, threshold=0.001):
    signals = []
    for i in range(1, len(df)):
        row = df.iloc[i]
        prev = df.iloc[i - 1]

        if pd.isna(row["ema_264"]) or pd.isna(row["dema_264"]) or pd.isna(row["ema_130"]):
            continue

        close = row["close"]

        def is_cluster(vals):
            band_min = min(vals)
            band_max = max(vals)
            return (band_max - band_min) / close <= threshold, band_min, band_max

        level = None
        band_min = band_max = None

        ok, mn, mx = is_cluster([row["ema_264"], row["dema_264"], row["ema_130"]])
        if ok:
            level = "L1"
            band_min, band_max = mn, mx
        else:
            ok2, mn2, mx2 = is_cluster([row["ema_264"], row["dema_264"]])
            if ok2:
                level = "L2"
                band_min, band_max = mn2, mx2

        if level is None:
            continue

        # Touch from below -> short
        if prev["close"] < band_min and row["high"] >= band_min:
            signals.append(
                {
                    "ts": df.index[i],
                    "side": "SHORT",
                    "level": level,
                    "price": row["close"],
                }
            )
        # Touch from above -> long
        elif prev["close"] > band_max and row["low"] <= band_max:
            signals.append(
                {
                    "ts": df.index[i],
                    "side": "LONG",
                    "level": level,
                    "price": row["close"],
                }
            )

    return signals


def build_trades_from_signals(signals):
    trades = []
    position = None

    for sig in signals:
        if position is None:
            position = {
                "side": sig["side"],
                "entry_time": sig["ts"],
                "entry_price": sig["price"],
                "level": sig["level"],
            }
            continue

        exit_price = sig["price"]
        if position["side"] == "LONG":
            pnl_pct = (exit_price / position["entry_price"] - 1) * 100
        else:
            pnl_pct = (position["entry_price"] / exit_price - 1) * 100

        trades.append(
            {
                "side": position["side"],
                "level": position["level"],
                "entry_time": position["entry_time"],
                "entry_price": position["entry_price"],
                "exit_time": sig["ts"],
                "exit_price": exit_price,
                "pnl_pct": pnl_pct,
            }
        )

        position = {
            "side": sig["side"],
            "entry_time": sig["ts"],
            "entry_price": sig["price"],
            "level": sig["level"],
        }

    return trades, position


def build_trade_markers(df, trades):
    entry_long_l1 = pd.Series(index=df.index, dtype=float)
    entry_short_l1 = pd.Series(index=df.index, dtype=float)
    entry_long_l2 = pd.Series(index=df.index, dtype=float)
    entry_short_l2 = pd.Series(index=df.index, dtype=float)
    exit_marks = pd.Series(index=df.index, dtype=float)

    for t in trades:
        level = t.get("level", "L1")
        if t["side"] == "LONG":
            if level == "L2":
                entry_long_l2.loc[t["entry_time"]] = t["entry_price"]
            else:
                entry_long_l1.loc[t["entry_time"]] = t["entry_price"]
        else:
            if level == "L2":
                entry_short_l2.loc[t["entry_time"]] = t["entry_price"]
            else:
                entry_short_l1.loc[t["entry_time"]] = t["entry_price"]
        exit_marks.loc[t["exit_time"]] = t["exit_price"]

    return entry_long_l1, entry_short_l1, entry_long_l2, entry_short_l2, exit_marks


def build_signal_markers(df, signals, offset_pct=0.003):
    entry_long_l1 = pd.Series(index=df.index, dtype=float)
    entry_short_l1 = pd.Series(index=df.index, dtype=float)
    entry_long_l2 = pd.Series(index=df.index, dtype=float)
    entry_short_l2 = pd.Series(index=df.index, dtype=float)

    for s in signals:
        ts = s["ts"]
        if ts not in df.index:
            continue
        row = df.loc[ts]
        low = row["low"]
        high = row["high"]
        level = s.get("level", "L1")
        if s["side"] == "LONG":
            y = low * (1 - offset_pct)
            if level == "L2":
                entry_long_l2.loc[ts] = y
            else:
                entry_long_l1.loc[ts] = y
        else:
            y = high * (1 + offset_pct)
            if level == "L2":
                entry_short_l2.loc[ts] = y
            else:
                entry_short_l1.loc[ts] = y

    return entry_long_l1, entry_short_l1, entry_long_l2, entry_short_l2


def compute_signal_moves(signals, df):
    moves = []
    if not signals:
        return moves

    index_list = list(df.index)
    index_map = {ts: i for i, ts in enumerate(index_list)}

    for i, s in enumerate(signals):
        ts = s["ts"]
        entry_price = s["price"]
        entry_idx = index_map.get(ts)
        exit_ts = None
        exit_price = None
        move_pct = None
        status = "OPEN"

        if i + 1 < len(signals):
            exit_ts = signals[i + 1]["ts"]
            exit_price = signals[i + 1]["price"]
            status = "CLOSED"
        else:
            exit_ts = df.index[-1]
            exit_price = df.iloc[-1]["close"]

        if exit_price is not None:
            if s["side"] == "LONG":
                move_pct = (exit_price / entry_price - 1) * 100
            else:
                move_pct = (entry_price / exit_price - 1) * 100

        moves.append(
            {
                "side": s["side"],
                "level": s.get("level", "L1"),
                "entry_time": ts,
                "entry_price": entry_price,
                "exit_time": exit_ts,
                "exit_price": exit_price,
                "move_pct": move_pct,
                "status": status,
            }
        )

    return moves


def draw_signal_list(ax, moves, max_lines=12):
    if ax is None:
        return
    lines = []
    if not moves:
        lines.append("No signals")
    else:
        lines.append("Signals (entry -> exit | move%)")
        view = moves[-max_lines:]
        for m in view:
            e_ts = m["entry_time"].strftime("%m-%d %H:%M")
            x_ts = m["exit_time"].strftime("%m-%d %H:%M")
            side = m["side"]
            lvl = m["level"]
            mv = m["move_pct"]
            lines.append(
                f"{lvl} {side} {e_ts} @{m['entry_price']:.2f} -> {x_ts} @{m['exit_price']:.2f} | {mv:+.2f}%"
            )
        if len(moves) > max_lines:
            lines.append(f"... {len(moves) - max_lines} more")

    text = "\n".join(lines)
    ax.text(
        0.01,
        0.98,
        text,
        transform=ax.transAxes,
        ha="left",
        va="top",
        color="#cccccc",
        fontsize=8,
        family="monospace",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#000000", edgecolor="#333333"),
    )


def notify_cross(ts, direction, price):
    msg = f"EMA 27/67 cross {direction} at {ts} | price {price:,.1f}"
    print(msg)

    try:
        from win10toast import ToastNotifier

        toaster = ToastNotifier()
        toaster.show_toast("EMA Cross", msg, duration=6, threaded=True)
        return
    except Exception:
        pass

    try:
        import winsound

        winsound.MessageBeep()
    except Exception:
        pass


def plot_moving_avgs(symbol, show=True, live=False):
    last_cross_ts = None
    fig = None
    axes = None
    running = True

    if show:
        plt.ion()

    def on_close(_):
        nonlocal running
        running = False

    while running:
        try:
            df = fetch_ohlcv(symbol, timeframe="1m", limit=1000)
            df = compute_indicators(df)

            cross_times = detect_crosses(df)
            cross_up, cross_down = split_crosses(df)

            if len(cross_times) > 0:
                latest_cross = cross_times[-1]
                if last_cross_ts is None or latest_cross > last_cross_ts:
                    curr = df.loc[latest_cross]
                    direction = "UP" if curr["ema_27"] > curr["ema_67"] else "DOWN"
                    notify_cross(latest_cross, direction, curr["close"])
                    last_cross_ts = latest_cross

            if show:
                if fig is None:
                    fig, axes = mpf.plot(
                        df,
                        type="candle",
                        style=build_style(),
                        addplot=build_addplots(df, cross_up=cross_up, cross_down=cross_down),
                        title=f"{symbol} 1m",
                        volume=True,
                        mav=(),
                        warn_too_much_data=50000,
                        returnfig=True,
                        figsize=(14, 8),
                    )
                    fig.canvas.mpl_connect("close_event", on_close)
                    draw_overlay(axes[0], df.iloc[-1])
                    plt.show(block=False)
                else:
                    ax = axes[0]
                    axv = axes[-1] if len(axes) > 1 else None
                    ax.clear()
                    if axv is not None:
                        axv.clear()
                    mpf.plot(
                        df,
                        type="candle",
                        style=build_style(),
                        addplot=build_addplots(df, cross_up=cross_up, cross_down=cross_down),
                        axtitle=f"{symbol} 1m",
                        ax=ax,
                        volume=axv,
                        mav=(),
                        warn_too_much_data=50000,
                        returnfig=False,
                    )
                    draw_overlay(ax, df.iloc[-1])

                plt.pause(0.1)

            if not live:
                break

            for _ in range(60):
                if not running:
                    break
                time.sleep(1)
                if show:
                    plt.pause(0.01)

        except Exception as e:
            print(f"Update error: {e}")
            time.sleep(5)

    return True


def choose_symbol(raw):
    resolved = resolve_symbol(raw)
    if resolved:
        return resolved

    markets = get_markets()
    needle = raw.upper()
    matches = [m for m in markets.keys() if needle in m.upper()]
    if matches:
        print("Symbol not found. Did you mean one of these?")
        for m in matches[:20]:
            print(f"  {m}")
    else:
        print("Symbol not found on this exchange.")
    return None


def symbol_base(symbol):
    return str(symbol).split("/")[0].split(":")[0].upper()


def is_usdt_symbol(symbol):
    s = str(symbol).upper()
    return "/USDT:" in s and s.endswith(":USDT")


def usdt_symbols_only(symbols):
    return [s for s in symbols if is_usdt_symbol(s)]


def _load_market_cap_cache():
    try:
        if not os.path.exists(MARKET_CAP_CACHE_PATH):
            return None
        with open(MARKET_CAP_CACHE_PATH, "r", encoding="utf-8") as f:
            data = json.load(f)
        if int(time.time()) - int(data.get("ts", 0)) > MARKET_CAP_CACHE_TTL:
            return None
        return data.get("caps") or {}
    except Exception:
        return None


def _save_market_cap_cache(caps):
    try:
        with open(MARKET_CAP_CACHE_PATH, "w", encoding="utf-8") as f:
            json.dump({"ts": int(time.time()), "caps": caps}, f)
    except Exception:
        pass


def get_market_caps_by_symbol(force_refresh=False):
    if not force_refresh:
        cached = _load_market_cap_cache()
        if cached:
            return {str(k).upper(): float(v) for k, v in cached.items()}

    caps = {}
    for page in range(1, 7):
        url = "https://api.coingecko.com/api/v3/coins/markets"
        params = {
            "vs_currency": "usd",
            "order": "market_cap_desc",
            "per_page": 250,
            "page": page,
            "sparkline": "false",
        }
        resp = requests.get(url, params=params, timeout=15)
        resp.raise_for_status()
        items = resp.json() or []
        if not items:
            break
        lowest_cap = None
        for item in items:
            ticker = str(item.get("symbol") or "").upper()
            cap = item.get("market_cap")
            if not ticker or not cap:
                continue
            cap = float(cap)
            lowest_cap = cap if lowest_cap is None else min(lowest_cap, cap)
            if cap > caps.get(ticker, 0):
                caps[ticker] = cap
        if lowest_cap is not None and lowest_cap < 500_000_000:
            break

    if caps:
        _save_market_cap_cache(caps)
    return caps


def filter_symbols_by_market_cap(symbols, selected_categories):
    selected = [c for c in selected_categories if c in MARKET_CAP_RANGES]
    if not selected:
        return symbols
    try:
        caps = get_market_caps_by_symbol()
    except Exception:
        return symbols

    out = []
    for sym in symbols:
        cap = caps.get(symbol_base(sym))
        if cap is None:
            continue
        for cat in selected:
            low, high = MARKET_CAP_RANGES[cat]
            if cap >= low and (high is None or cap < high):
                out.append(sym)
                break
    return out


def fetch_last_days(symbol, days=10, extra_days=2, verbose=False):
    now_ms = int(time.time() * 1000)
    since_ms = now_ms - (days + extra_days) * 24 * 60 * 60 * 1000
    target_bars = days * 1440
    df = fetch_ohlcv_range(
        symbol,
        timeframe="1m",
        since_ms=since_ms,
        limit=1000,
        max_bars=target_bars + 500,
        verbose=verbose,
    )
    if df.empty:
        return df
    if len(df) < int(target_bars * 0.5):
        print(f"Warning: only {len(df)} bars loaded (expected ~{target_bars}).")
        return df
    return df.tail(target_bars)


def _timeframe_minutes(timeframe):
    tf = timeframe.strip().lower()
    if tf.endswith("m"):
        return int(tf[:-1])
    if tf.endswith("h"):
        return int(tf[:-1]) * 60
    if tf.endswith("d"):
        return int(tf[:-1]) * 1440
    raise ValueError(f"Unsupported timeframe: {timeframe}")


def fetch_last_days_tf(symbol, days=10, timeframe="1h", extra_days=2, verbose=False):
    minutes = _timeframe_minutes(timeframe)
    bars_per_day = int(1440 / minutes)
    target_bars = days * bars_per_day
    now_ms = int(time.time() * 1000)
    since_ms = now_ms - (days + extra_days) * 24 * 60 * 60 * 1000
    df = fetch_ohlcv_range(
        symbol,
        timeframe=timeframe,
        since_ms=since_ms,
        limit=1000,
        max_bars=target_bars + 1000,
        verbose=verbose,
    )
    if df.empty:
        return df
    if len(df) < int(target_bars * 0.5):
        print(f"Warning: only {len(df)} bars loaded (expected ~{target_bars}).")
        return df
    return df.tail(target_bars)


def _first_hit(df, start_idx, end_idx, base, min_move):
    up_level = base * (1 + min_move)
    dn_level = base * (1 - min_move)
    hit_idx = None
    hit_dir = None
    for i in range(start_idx + 1, end_idx + 1):
        row = df.iloc[i]
        hit_up = row["high"] >= up_level
        hit_dn = row["low"] <= dn_level
        if hit_up and hit_dn:
            hit_idx = i
            hit_dir = "BOTH"
            break
        if hit_up:
            hit_idx = i
            hit_dir = "UP"
            break
        if hit_dn:
            hit_idx = i
            hit_dir = "DOWN"
            break
    return hit_idx, hit_dir


def analyze_cross_success(df, min_move=0.01):
    cross_times = detect_crosses(df)
    stars = pd.Series(index=df.index, dtype=float)
    events = []

    for i, ts in enumerate(cross_times):
        idx = df.index.get_loc(ts)
        if i + 1 < len(cross_times):
            end_idx = df.index.get_loc(cross_times[i + 1]) - 1
        else:
            end_idx = len(df) - 1

        if end_idx <= idx:
            continue

        future = df.iloc[idx + 1:end_idx + 1]
        base = df.loc[ts, "close"]
        max_up = (future["high"].max() - base) / base
        max_dn = (base - future["low"].min()) / base

        hit_idx, hit_dir = _first_hit(df, idx, end_idx, base, min_move)
        success = (max_up >= min_move) or (max_dn >= min_move)

        direction = "UP" if df.loc[ts, "ema_27"] > df.loc[ts, "ema_67"] else "DOWN"
        move_dir = "UP" if max_up >= max_dn else "DOWN"

        if success:
            stars.loc[ts] = base

        events.append({
            "ts": ts,
            "direction": direction,
            "move_dir": move_dir,
            "max_up": max_up,
            "max_dn": max_dn,
            "success": success,
            "hit_dir": hit_dir,
            "hit_idx": hit_idx,
            "start_idx": idx,
            "end_idx": end_idx,
            "base": base,
        })

    return stars, events, cross_times


def is_full_body(row, min_body_ratio=0.7):
    info = analyze_candle(row["open"], row["high"], row["low"], row["close"])
    return info["is_full_body"] and info["ratio"] >= min_body_ratio


def bearish_break_down(row, ema_val, min_body_ratio=0.7, min_penetration=0.5):
    if row["close"] >= row["open"]:
        return False
    if not is_full_body(row, min_body_ratio):
        return False
    if not (row["open"] > ema_val and row["close"] < ema_val):
        return False
    body = row["open"] - row["close"]
    below = ema_val - row["close"]
    return (below / body) >= min_penetration


def bullish_break_up(row, ema_val, min_body_ratio=0.7, min_penetration=0.5):
    if row["close"] <= row["open"]:
        return False
    if not is_full_body(row, min_body_ratio):
        return False
    if not (row["open"] < ema_val and row["close"] > ema_val):
        return False
    body = row["close"] - row["open"]
    above = row["close"] - ema_val
    return (above / body) >= min_penetration


def detect_white_ma_strategy(
    df,
    min_body_ratio=0.7,
    min_penetration=0.5,
    tp_pct=0.005,
):
    trades = []
    position = None
    bias = None
    touched = False

    for i in range(1, len(df)):
        row = df.iloc[i]
        prev = df.iloc[i - 1]
        ema_val = row["ema_264"]

        cross_up = prev["ema_27"] <= prev["ema_67"] and row["ema_27"] > row["ema_67"]
        cross_dn = prev["ema_27"] >= prev["ema_67"] and row["ema_27"] < row["ema_67"]

        # Update bias only when not in a position
        if position is None:
            if cross_up:
                bias = "LONG"
                touched = False
            elif cross_dn:
                bias = "SHORT"
                touched = False

        # Manage open position
        if position is not None:
            if position["side"] == "LONG":
                if row["high"] >= position["tp"]:
                    exit_price = position["tp"]
                    pnl_pct = (exit_price / position["entry_price"] - 1) * 100
                    trades.append(
                        {
                            "side": "LONG",
                            "entry_time": position["entry_time"],
                            "entry_price": position["entry_price"],
                            "exit_time": df.index[i],
                            "exit_price": exit_price,
                            "pnl_pct": pnl_pct,
                            "reason": "TP",
                        }
                    )
                    position = None
                    bias = None
                    touched = False
                    continue

                if bearish_break_down(row, ema_val, min_body_ratio, min_penetration):
                    exit_price = row["close"]
                    pnl_pct = (exit_price / position["entry_price"] - 1) * 100
                    trades.append(
                        {
                            "side": "LONG",
                            "entry_time": position["entry_time"],
                            "entry_price": position["entry_price"],
                            "exit_time": df.index[i],
                            "exit_price": exit_price,
                            "pnl_pct": pnl_pct,
                            "reason": "SL",
                        }
                    )
                    position = None
                    bias = None
                    touched = False
                    continue

            else:  # SHORT
                if row["low"] <= position["tp"]:
                    exit_price = position["tp"]
                    pnl_pct = (position["entry_price"] / exit_price - 1) * 100
                    trades.append(
                        {
                            "side": "SHORT",
                            "entry_time": position["entry_time"],
                            "entry_price": position["entry_price"],
                            "exit_time": df.index[i],
                            "exit_price": exit_price,
                            "pnl_pct": pnl_pct,
                            "reason": "TP",
                        }
                    )
                    position = None
                    bias = None
                    touched = False
                    continue

                if bullish_break_up(row, ema_val, min_body_ratio, min_penetration):
                    exit_price = row["close"]
                    pnl_pct = (position["entry_price"] / exit_price - 1) * 100
                    trades.append(
                        {
                            "side": "SHORT",
                            "entry_time": position["entry_time"],
                            "entry_price": position["entry_price"],
                            "exit_time": df.index[i],
                            "exit_price": exit_price,
                            "pnl_pct": pnl_pct,
                            "reason": "SL",
                        }
                    )
                    position = None
                    bias = None
                    touched = False
                    continue

        # Entry logic (requires prior cross)
        if position is None and bias is not None:
            if not touched and row["high"] >= ema_val and row["low"] <= ema_val:
                touched = True

            if bias == "SHORT" and touched and bearish_break_down(row, ema_val, min_body_ratio, min_penetration):
                entry_price = row["close"]
                position = {
                    "side": "SHORT",
                    "entry_time": df.index[i],
                    "entry_price": entry_price,
                    "tp": entry_price * (1 - tp_pct),
                }
                touched = False

            if bias == "LONG" and touched and bullish_break_up(row, ema_val, min_body_ratio, min_penetration):
                entry_price = row["close"]
                position = {
                    "side": "LONG",
                    "entry_time": df.index[i],
                    "entry_price": entry_price,
                    "tp": entry_price * (1 + tp_pct),
                }
                touched = False

    return trades, position


def build_white_markers(df, trades, open_pos=None, offset_pct=0.003):
    entry_short = pd.Series(index=df.index, dtype=float)
    entry_long = pd.Series(index=df.index, dtype=float)
    exit_tp = pd.Series(index=df.index, dtype=float)
    exit_sl = pd.Series(index=df.index, dtype=float)

    for t in trades:
        ts = t["entry_time"]
        if ts in df.index:
            row = df.loc[ts]
            if t["side"] == "LONG":
                entry_long.loc[ts] = row["low"] * (1 - offset_pct)
            else:
                entry_short.loc[ts] = row["high"] * (1 + offset_pct)

        x_ts = t["exit_time"]
        if x_ts in df.index:
            row = df.loc[x_ts]
            if t.get("reason") == "TP":
                if t["side"] == "LONG":
                    exit_tp.loc[x_ts] = row["high"] * (1 + offset_pct)
                else:
                    exit_tp.loc[x_ts] = row["low"] * (1 - offset_pct)
            else:
                if t["side"] == "LONG":
                    exit_sl.loc[x_ts] = row["low"] * (1 - offset_pct)
                else:
                    exit_sl.loc[x_ts] = row["high"] * (1 + offset_pct)

    if open_pos is not None:
        ts = open_pos["entry_time"]
        if ts in df.index:
            row = df.loc[ts]
            if open_pos["side"] == "LONG":
                entry_long.loc[ts] = row["low"] * (1 - offset_pct)
            else:
                entry_short.loc[ts] = row["high"] * (1 + offset_pct)

    return entry_short, entry_long, exit_tp, exit_sl


def _scatter_from_series(ax, df, series, marker, color, size=90, zorder=5, alpha=1.0):
    if ax is None or series is None:
        return None
    xs = []
    ys = []
    for ts, y in series.dropna().items():
        if ts in df.index:
            xs.append(df.index.get_loc(ts))
            ys.append(y)
    if not xs:
        return None
    return ax.scatter(xs, ys, marker=marker, s=size, color=color, zorder=zorder, alpha=alpha)


def attach_white_hover(fig, ax, df, trades, open_pos=None, pad_bars=50, zoom_on_hover=True):
    if ax is None:
        return

    points = []
    x_entry = []
    y_entry = []
    x_tp = []
    y_tp = []
    x_sl = []
    y_sl = []

    for t in trades:
        e_idx = df.index.get_loc(t["entry_time"])
        x_entry.append(e_idx)
        y_entry.append(t["entry_price"])

        x_idx = df.index.get_loc(t["exit_time"])
        if t.get("reason") == "TP":
            x_tp.append(x_idx)
            y_tp.append(t["exit_price"])
        else:
            x_sl.append(x_idx)
            y_sl.append(t["exit_price"])

        points.append(
            {
                "entry_idx": e_idx,
                "exit_idx": x_idx,
                "entry_price": t["entry_price"],
                "exit_price": t["exit_price"],
                "reason": t.get("reason", ""),
                "side": t.get("side", "SHORT"),
                "entry_time": t["entry_time"],
                "exit_time": t["exit_time"],
                "pnl_pct": t.get("pnl_pct"),
            }
        )

    if open_pos is not None:
        e_idx = df.index.get_loc(open_pos["entry_time"])
        x_entry.append(e_idx)
        y_entry.append(open_pos["entry_price"])
        points.append(
            {
                "entry_idx": e_idx,
                "exit_idx": len(df) - 1,
                "entry_price": open_pos["entry_price"],
                "exit_price": df.iloc[-1]["close"],
                "reason": "OPEN",
                "side": open_pos.get("side", "SHORT"),
                "entry_time": open_pos["entry_time"],
                "exit_time": df.index[-1],
                "pnl_pct": None,
            }
        )

    entry_sc = ax.scatter(x_entry, y_entry, marker="v", s=120, color="#f6465d", zorder=6)
    tp_sc = ax.scatter(x_tp, y_tp, marker="^", s=110, color="#00c087", zorder=6)
    sl_sc = ax.scatter(x_sl, y_sl, marker="x", s=100, color="#ffffff", zorder=6)

    hi_entry = ax.scatter([], [], marker="v", s=200, color="#f6465d", zorder=7)
    hi_exit = ax.scatter([], [], marker="o", s=160, color="#ffffff", zorder=7)

    hover_caption = ax.annotate(
        "",
        xy=(0, 0),
        xytext=(0, -18),
        textcoords="offset points",
        ha="center",
        va="top",
        color="#cccccc",
        fontsize=9,
        bbox=dict(boxstyle="round,pad=0.2", facecolor="#000000", edgecolor="#333333"),
        visible=False,
    )

    ann = ax.annotate(
        "",
        xy=(0, 0),
        xytext=(0.01, 0.98),
        textcoords="axes fraction",
        ha="left",
        va="top",
        color="#cccccc",
        fontsize=9,
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#000000", edgecolor="#333333"),
        visible=False,
    )

    full_xlim = (0, len(df) - 1)
    full_ylim = ax.get_ylim()
    active = {"idx": None, "kind": None}

    def set_focus(p):
        start = max(0, p["entry_idx"] - pad_bars)
        end = min(len(df) - 1, p["exit_idx"] + pad_bars)
        if end <= start:
            end = min(len(df) - 1, start + pad_bars)
        window = df.iloc[start:end + 1]
        y_min = window["low"].min()
        y_max = window["high"].max()
        pad = (y_max - y_min) * 0.06 if y_max > y_min else y_min * 0.01

        ax.set_xlim(start, end)
        ax.set_ylim(y_min - pad, y_max + pad)

        entry_sc.set_alpha(0.2)
        tp_sc.set_alpha(0.2)
        sl_sc.set_alpha(0.2)

        hi_entry.set_offsets([[p["entry_idx"], p["entry_price"]]])
        hi_exit.set_offsets([[p["exit_idx"], p["exit_price"]]])

        pnl = p.get("pnl_pct")
        pnl_text = f"{pnl:+.2f}%" if pnl is not None else "OPEN"
        ann.set_text(
            f"{p['side']} | {p['entry_time']:%m-%d %H:%M} -> {p['exit_time']:%m-%d %H:%M}\n"
            f"Entry {p['entry_price']:.2f} | Exit {p['exit_price']:.2f} | {pnl_text} | {p['reason']}"
        )
        ann.set_visible(True)

    def clear_focus():
        ax.set_xlim(*full_xlim)
        ax.set_ylim(*full_ylim)
        entry_sc.set_alpha(1.0)
        tp_sc.set_alpha(1.0)
        sl_sc.set_alpha(1.0)
        hi_entry.set_offsets([[float("nan"), float("nan")]])
        hi_exit.set_offsets([[float("nan"), float("nan")]])
        hover_caption.set_visible(False)
        ann.set_visible(False)

    def find_trade(event):
        if event.inaxes != ax or event.xdata is None or event.ydata is None:
            return None, None
        x = event.xdata
        y = event.ydata
        best = None
        best_score = None
        best_kind = None
        for i, p in enumerate(points):
            for kind, (px, py) in (
                ("ENTRY", (p["entry_idx"], p["entry_price"])),
                ("EXIT", (p["exit_idx"], p["exit_price"])),
            ):
                dx = abs(x - px)
                dy = abs(y - py)
                if dx <= 2 and dy <= py * 0.003:
                    score = dx + (dy / (py * 0.003))
                    if best is None or score < best_score:
                        best = i
                        best_score = score
                        best_kind = kind
        return best, best_kind

    if zoom_on_hover:
        def on_move(event):
            idx, kind = find_trade(event)
            if idx is None:
                if active["idx"] is not None:
                    active["idx"] = None
                    active["kind"] = None
                    if zoom_on_hover:
                        clear_focus()
                    hover_caption.set_visible(False)
                    fig.canvas.draw_idle()
                try:
                    fig.canvas.set_cursor("arrow")
                except Exception:
                    pass
                return
            if active["idx"] == idx and active["kind"] == kind:
                try:
                    fig.canvas.set_cursor("hand2")
                except Exception:
                    pass
                return
            active["idx"] = idx
            active["kind"] = kind
            if zoom_on_hover:
                set_focus(points[idx])
            if kind:
                p = points[idx]
                if kind == "ENTRY":
                    caption = "White MA SHORT entry"
                    hover_caption.xy = (p["entry_idx"], p["entry_price"])
                else:
                    reason = p.get("reason", "")
                    caption = f"Exit {reason}".strip()
                    hover_caption.xy = (p["exit_idx"], p["exit_price"])
                hover_caption.set_text(caption)
                hover_caption.set_visible(True)
            try:
                fig.canvas.set_cursor("hand2")
            except Exception:
                pass
            fig.canvas.draw_idle()

        fig.canvas.mpl_connect("motion_notify_event", on_move)


def attach_trade_list_interaction(
    fig,
    ax_price,
    ax_list,
    df,
    trades,
    open_pos=None,
    pad_bars=50,
    base_scatters=None,
):
    if ax_price is None or ax_list is None:
        return

    if not trades and open_pos is None:
        ax_list.clear()
        ax_list.set_axis_off()
        ax_list.set_facecolor("#000000")
        ax_list.text(
            0.01,
            0.98,
            "Trades (hover to highlight, click to zoom)",
            transform=ax_list.transAxes,
            ha="left",
            va="top",
            color="#cccccc",
            fontsize=9,
            family="monospace",
        )
        ax_list.text(
            0.01,
            0.90,
            "No trades",
            transform=ax_list.transAxes,
            ha="left",
            va="top",
            color="#cccccc",
            fontsize=9,
            family="monospace",
        )
        fig.canvas.draw_idle()
        return

    points = []
    for t in trades:
        tp1_time = t.get("tp1_time")
        tp2_time = t.get("tp2_time")
        stop_time = t.get("stop_time")
        points.append(
            {
                "entry_idx": df.index.get_loc(t["entry_time"]),
                "exit_idx": df.index.get_loc(t["exit_time"]),
                "entry_price": t["entry_price"],
                "exit_price": t["exit_price"],
                "tp1_idx": df.index.get_loc(tp1_time) if tp1_time is not None else None,
                "tp1_price": t.get("tp1_price"),
                "tp2_idx": df.index.get_loc(tp2_time) if tp2_time is not None else None,
                "tp2_price": t.get("tp2_price"),
                "stop_idx": df.index.get_loc(stop_time) if stop_time is not None else None,
                "stop_price": t.get("stop_price"),
                "exit_kind": t.get("exit_kind"),
                "reason": t.get("reason", ""),
                "side": t.get("side", "SHORT"),
                "entry_time": t["entry_time"],
                "exit_time": t["exit_time"],
                "pnl_pct": t.get("pnl_pct"),
                "label": f"{t['entry_time']:%m-%d %H:%M} -> {t['exit_time']:%m-%d %H:%M}",
            }
        )

    if open_pos is not None:
        points.append(
            {
                "entry_idx": df.index.get_loc(open_pos["entry_time"]),
                "exit_idx": len(df) - 1,
                "entry_price": open_pos["entry_price"],
                "exit_price": df.iloc[-1]["close"],
                "tp1_idx": None,
                "tp1_price": None,
                "tp2_idx": None,
                "tp2_price": None,
                "stop_idx": None,
                "stop_price": None,
                "exit_kind": None,
                "reason": "OPEN",
                "side": open_pos.get("side", "SHORT"),
                "entry_time": open_pos["entry_time"],
                "exit_time": df.index[-1],
                "pnl_pct": None,
                "label": f"{open_pos['entry_time']:%m-%d %H:%M} -> OPEN",
            }
        )

    # Build interactive list
    ax_list.clear()
    ax_list.set_axis_off()
    ax_list.set_facecolor("#000000")
    title = ax_list.text(
        0.01,
        0.98,
        "Trades (hover to highlight, click to zoom)",
        transform=ax_list.transAxes,
        ha="left",
        va="top",
        color="#cccccc",
        fontsize=9,
        family="monospace",
    )

    visible_lines = 8
    scroll = {"start": 0}
    line_texts = []

    def render_lines():
        nonlocal line_texts
        for t in line_texts:
            t.remove()
        line_texts = []

        y = 0.90
        start = scroll["start"]
        end = min(len(points), start + visible_lines)
        for i in range(start, end):
            p = points[i]
            pnl = p["pnl_pct"]
            pnl_text = f"{pnl:+.2f}%" if pnl is not None else "OPEN"
            detail_parts = []
            if p.get("tp1_price") is not None:
                detail_parts.append(f"T1 {fmt(p['tp1_price'])}")
            if p.get("tp2_price") is not None:
                detail_parts.append(f"T2 {fmt(p['tp2_price'])}")
            if p.get("stop_price") is not None:
                detail_parts.append(f"SL {fmt(p['stop_price'])}")
            detail = f" | {' '.join(detail_parts)}" if detail_parts else ""
            line = f"{i+1}. {p['side']} {p['label']} | {pnl_text} | {p['reason']}{detail}"
            txt = ax_list.text(
                0.01,
                y,
                line,
                transform=ax_list.transAxes,
                ha="left",
                va="top",
                color="#cccccc",
                fontsize=9,
                family="monospace",
            )
            line_texts.append(txt)
            y -= 0.06

        total = len(points)
        info = f"Showing {start+1}-{end} of {total} (scroll wheel)"
        if hasattr(render_lines, "info_text"):
            render_lines.info_text.set_text(info)
        else:
            render_lines.info_text = ax_list.text(
                0.01,
                0.02,
                info,
                transform=ax_list.transAxes,
                ha="left",
                va="bottom",
                color="#666666",
                fontsize=8,
                family="monospace",
            )

        fig.canvas.draw_idle()

    render_lines()

    detail_text = ax_list.text(
        0.01,
        0.08,
        "",
        transform=ax_list.transAxes,
        ha="left",
        va="bottom",
        color="#9e9e9e",
        fontsize=8,
        family="monospace",
        visible=False,
    )

    def _fmt_ts(ts):
        try:
            return ts.strftime("%m-%d %H:%M")
        except Exception:
            return str(ts)

    def format_details(p):
        line1 = f"Entry {_fmt_ts(p['entry_time'])} @ {fmt(p['entry_price'])}"
        line2 = f"Exit  {_fmt_ts(p['exit_time'])} @ {fmt(p['exit_price'])}"
        extras = []
        if p.get("tp1_price") is not None:
            extras.append(f"TP1 {fmt(p['tp1_price'])}")
        if p.get("tp2_price") is not None:
            extras.append(f"TP2 {fmt(p['tp2_price'])}")
        if p.get("stop_price") is not None:
            extras.append(f"SL {fmt(p['stop_price'])}")
        if extras:
            return f"{line1}\n{line2}\n" + " | ".join(extras)
        return f"{line1}\n{line2}"

    full_xlim = (0, len(df) - 1)
    full_ylim = ax_price.get_ylim()

    entry_short_sc = ax_price.scatter([], [], marker="v", s=200, color="#f6465d", zorder=7)
    entry_long_sc = ax_price.scatter([], [], marker="^", s=200, color="#00c087", zorder=7)
    exit_tp_sc = ax_price.scatter([], [], marker="^", s=180, color="#00c087", zorder=7)
    exit_sl_sc = ax_price.scatter([], [], marker="x", s=160, color="#ffffff", zorder=7)
    tp1_sc = ax_price.scatter([], [], marker="*", s=170, color="#4fa3ff", zorder=7)
    tp2_sc = ax_price.scatter([], [], marker="*", s=190, color="#ffd400", zorder=7)
    stop_sc = ax_price.scatter([], [], marker="X", s=160, color="#ffb74d", zorder=7)

    focus = {"idx": None, "locked": False}

    def set_hover(idx):
        p = points[idx]
        if p["side"] == "LONG":
            entry_long_sc.set_offsets([[p["entry_idx"], p["entry_price"]]])
            entry_short_sc.set_offsets([[float("nan"), float("nan")]])
        else:
            entry_short_sc.set_offsets([[p["entry_idx"], p["entry_price"]]])
            entry_long_sc.set_offsets([[float("nan"), float("nan")]])
        exit_kind = str(p.get("exit_kind") or p.get("reason") or "").upper()
        is_sl = exit_kind in ("SL", "STOP", "STOPLOSS")
        if is_sl:
            exit_sl_sc.set_offsets([[p["exit_idx"], p["exit_price"]]])
            exit_tp_sc.set_offsets([[float("nan"), float("nan")]])
        else:
            exit_tp_sc.set_offsets([[p["exit_idx"], p["exit_price"]]])
            exit_sl_sc.set_offsets([[float("nan"), float("nan")]])
        tp1_sc.set_offsets([[float("nan"), float("nan")]])
        tp2_sc.set_offsets([[float("nan"), float("nan")]])
        stop_sc.set_offsets([[float("nan"), float("nan")]])

    def clear_hover():
        entry_short_sc.set_offsets([[float("nan"), float("nan")]])
        entry_long_sc.set_offsets([[float("nan"), float("nan")]])
        exit_tp_sc.set_offsets([[float("nan"), float("nan")]])
        exit_sl_sc.set_offsets([[float("nan"), float("nan")]])
        tp1_sc.set_offsets([[float("nan"), float("nan")]])
        tp2_sc.set_offsets([[float("nan"), float("nan")]])
        stop_sc.set_offsets([[float("nan"), float("nan")]])

    def set_focus(idx):
        p = points[idx]
        start = max(0, p["entry_idx"] - pad_bars)
        end = min(len(df) - 1, p["exit_idx"] + pad_bars)
        if end <= start:
            end = min(len(df) - 1, start + pad_bars)

        window = df.iloc[start:end + 1]
        y_min = window["low"].min()
        y_max = window["high"].max()
        pad = (y_max - y_min) * 0.06 if y_max > y_min else y_min * 0.01

        ax_price.set_xlim(start, end)
        ax_price.set_ylim(y_min - pad, y_max + pad)

        if p["side"] == "LONG":
            entry_long_sc.set_offsets([[p["entry_idx"], p["entry_price"]]])
            entry_short_sc.set_offsets([[float("nan"), float("nan")]])
        else:
            entry_short_sc.set_offsets([[p["entry_idx"], p["entry_price"]]])
            entry_long_sc.set_offsets([[float("nan"), float("nan")]])
        exit_kind = str(p.get("exit_kind") or p.get("reason") or "").upper()
        is_sl = exit_kind in ("SL", "STOP", "STOPLOSS")
        if is_sl:
            exit_sl_sc.set_offsets([[p["exit_idx"], p["exit_price"]]])
            exit_tp_sc.set_offsets([[float("nan"), float("nan")]])
        else:
            exit_tp_sc.set_offsets([[p["exit_idx"], p["exit_price"]]])
            exit_sl_sc.set_offsets([[float("nan"), float("nan")]])

        if p.get("tp1_idx") is not None and p.get("tp1_price") is not None:
            tp1_sc.set_offsets([[p["tp1_idx"], p["tp1_price"]]])
        else:
            tp1_sc.set_offsets([[float("nan"), float("nan")]])
        if p.get("tp2_idx") is not None and p.get("tp2_price") is not None:
            tp2_sc.set_offsets([[p["tp2_idx"], p["tp2_price"]]])
        else:
            tp2_sc.set_offsets([[float("nan"), float("nan")]])
        if p.get("stop_idx") is not None and p.get("stop_price") is not None:
            stop_sc.set_offsets([[p["stop_idx"], p["stop_price"]]])
        else:
            stop_sc.set_offsets([[float("nan"), float("nan")]])

        detail_text.set_text(format_details(p))
        detail_text.set_visible(True)

        if base_scatters:
            for sc in base_scatters:
                if sc is not None:
                    sc.set_alpha(0.15)

        fig.canvas.draw_idle()

    def clear_focus():
        ax_price.set_xlim(*full_xlim)
        ax_price.set_ylim(*full_ylim)
        entry_short_sc.set_offsets([[float("nan"), float("nan")]])
        entry_long_sc.set_offsets([[float("nan"), float("nan")]])
        exit_tp_sc.set_offsets([[float("nan"), float("nan")]])
        exit_sl_sc.set_offsets([[float("nan"), float("nan")]])
        tp1_sc.set_offsets([[float("nan"), float("nan")]])
        tp2_sc.set_offsets([[float("nan"), float("nan")]])
        stop_sc.set_offsets([[float("nan"), float("nan")]])
        detail_text.set_visible(False)
        if base_scatters:
            for sc in base_scatters:
                if sc is not None:
                    sc.set_alpha(1.0)
        fig.canvas.draw_idle()

    def highlight_line(idx):
        for j, t in enumerate(line_texts):
            absolute_idx = scroll["start"] + j
            t.set_color("#2f8cff" if idx is not None and absolute_idx == idx else "#cccccc")
        fig.canvas.draw_idle()

    def find_line(event):
        if event.inaxes != ax_list or event.ydata is None:
            return None
        y = event.ydata
        for i, txt in enumerate(line_texts):
            bbox = txt.get_window_extent(renderer=fig.canvas.get_renderer())
            inv = ax_list.transAxes.inverted()
            (x0, y0), (x1, y1) = inv.transform([[bbox.x0, bbox.y0], [bbox.x1, bbox.y1]])
            if y0 <= y <= y1:
                return scroll["start"] + i
        return None

    def on_move(event):
        if focus["locked"]:
            return
        idx = find_line(event)
        highlight_line(idx)
        if idx is None:
            clear_hover()
        else:
            set_hover(idx)

    def on_click(event):
        if event.inaxes != ax_list:
            return
        idx = find_line(event)
        if idx is None:
            return
        if focus["locked"] and focus["idx"] == idx:
            focus["locked"] = False
            focus["idx"] = None
            clear_focus()
            highlight_line(None)
        else:
            focus["locked"] = True
            focus["idx"] = idx
            set_focus(idx)
            highlight_line(idx)

    def on_scroll(event):
        if event.inaxes != ax_list:
            return
        page = max(1, visible_lines)
        if event.button == "up":
            scroll["start"] = max(0, scroll["start"] - page)
        elif event.button == "down":
            max_start = max(0, len(points) - visible_lines)
            scroll["start"] = min(max_start, scroll["start"] + page)
        render_lines()

    fig.canvas.mpl_connect("motion_notify_event", on_move)
    fig.canvas.mpl_connect("button_press_event", on_click)
    fig.canvas.mpl_connect("scroll_event", on_scroll)


def summarize_conditions(df, events, top_n=5):
    if not events:
        print("No crosses found in last 10 days.")
        return

    def slope(series, n=10):
        if len(series) < n + 1:
            return 0.0
        return series.iloc[-1] - series.iloc[-n - 1]

    def collect_conditions(ev):
        ts = ev["ts"]
        row = df.loc[ts]
        idx = df.index.get_loc(ts)
        window = df.iloc[max(0, idx - 20):idx + 1]
        cond = {
            "price_above_ema130": row["close"] > row["ema_130"],
            "price_above_ema264": row["close"] > row["ema_264"],
            "ema27_above_ema130": row["ema_27"] > row["ema_130"],
            "ema27_above_ema264": row["ema_27"] > row["ema_264"],
            "ema67_above_ema130": row["ema_67"] > row["ema_130"],
            "ema67_above_ema264": row["ema_67"] > row["ema_264"],
            "ema27_slope_up": slope(df["ema_27"].iloc[:idx + 1]) > 0,
            "ema67_slope_up": slope(df["ema_67"].iloc[:idx + 1]) > 0,
            "volume_above_avg": row["volume"] > window["volume"].mean(),
            "cross_up": ev["direction"] == "UP",
        }

        # Support/holding conditions until hit
        hit_idx = ev["hit_idx"]
        if hit_idx is not None and ev["success"]:
            path = df.iloc[idx:hit_idx + 1]
            cond["held_above_ema130"] = (path["close"] >= path["ema_130"]).all()
            cond["held_above_ema264"] = (path["close"] >= path["ema_264"]).all()
            cond["held_below_ema130"] = (path["close"] <= path["ema_130"]).all()
            cond["held_below_ema264"] = (path["close"] <= path["ema_264"]).all()
        else:
            cond["held_above_ema130"] = False
            cond["held_above_ema264"] = False
            cond["held_below_ema130"] = False
            cond["held_below_ema264"] = False

        return cond

    success_events = [e for e in events if e["success"]]
    fail_events = [e for e in events if not e["success"]]

    if not success_events:
        print("No qualifying crosses found in last 10 days.")
        return

    succ_pairs = [(ev, collect_conditions(ev)) for ev in success_events]
    fail_pairs = [(ev, collect_conditions(ev)) for ev in fail_events] if fail_events else []

    names = list(succ_pairs[0][1].keys())

    def ratio(pairs, name):
        if not pairs:
            return 0.0
        return sum(cond[name] for _, cond in pairs) / len(pairs)

    print("\nConditions shared by ALL successful crosses (100%):")
    shared = [n for n in names if all(cond[n] for _, cond in succ_pairs)]
    if shared:
        for n in shared:
            print(f"- {n}")
    else:
        print("- none")

    print(f"\nTop {top_n} conditions in successful crosses:")
    succ_rank = sorted(
        [(n, ratio(succ_pairs, n)) for n in names],
        key=lambda x: x[1],
        reverse=True,
    )[:top_n]
    for n, r in succ_rank:
        print(f"- {n}: {r*100:.0f}%")

    print(f"\nTop {top_n} conditions with biggest success-vs-fail gap:")
    gap_rank = sorted(
        [
            (n, ratio(succ_pairs, n), ratio(fail_pairs, n))
            for n in names
        ],
        key=lambda x: x[1] - x[2],
        reverse=True,
    )[:top_n]
    for n, sr, fr in gap_rank:
        print(f"- {n}: {sr*100:.0f}% vs {fr*100:.0f}%")

    # Repeating patterns
    pattern_keys = [
        "price_above_ema130",
        "price_above_ema264",
        "ema27_above_ema130",
        "ema67_above_ema130",
        "ema27_above_ema264",
        "ema67_above_ema264",
        "volume_above_avg",
        "held_above_ema130",
        "held_above_ema264",
        "held_below_ema130",
        "held_below_ema264",
    ]

    patterns = {}
    for ev, cond in succ_pairs:
        key = (ev["direction"],) + tuple(1 if cond[k] else 0 for k in pattern_keys)
        patterns.setdefault(key, []).append(ev["ts"])

    repeated = [(k, v) for k, v in patterns.items() if len(v) >= 2]
    repeated.sort(key=lambda x: len(x[1]), reverse=True)

    print("\nRepeating successful patterns (>=2 occurrences):")
    if not repeated:
        print("- none")
    else:
        for key, ts_list in repeated[:3]:
            direction = key[0]
            flags = key[1:]
            true_conds = [pattern_keys[i] for i, v in enumerate(flags) if v]
            examples = ", ".join(str(ts) for ts in ts_list[:3])
            print(f"- count {len(ts_list)} | dir {direction} | {', '.join(true_conds)}")
            print(f"  examples: {examples}")


def _zigzag_pivots(series, threshold_pct=0.01):
    pivots = []
    if series.empty:
        return pivots

    last_idx = 0
    last_price = series.iloc[0]
    direction = None
    extreme_idx = last_idx
    extreme_price = last_price

    for i in range(1, len(series)):
        price = series.iloc[i]
        if direction is None:
            if price >= last_price * (1 + threshold_pct):
                direction = "up"
                pivots.append((last_idx, last_price, "low"))
                extreme_idx = i
                extreme_price = price
            elif price <= last_price * (1 - threshold_pct):
                direction = "down"
                pivots.append((last_idx, last_price, "high"))
                extreme_idx = i
                extreme_price = price
        elif direction == "up":
            if price > extreme_price:
                extreme_price = price
                extreme_idx = i
            elif price <= extreme_price * (1 - threshold_pct):
                pivots.append((extreme_idx, extreme_price, "high"))
                direction = "down"
                extreme_idx = i
                extreme_price = price
        elif direction == "down":
            if price < extreme_price:
                extreme_price = price
                extreme_idx = i
            elif price >= extreme_price * (1 + threshold_pct):
                pivots.append((extreme_idx, extreme_price, "low"))
                direction = "up"
                extreme_idx = i
                extreme_price = price

    if direction == "up":
        pivots.append((extreme_idx, extreme_price, "high"))
    elif direction == "down":
        pivots.append((extreme_idx, extreme_price, "low"))

    return pivots


def _fractal_pivots(df, window=3):
    pivots = []
    highs = df["high"].values
    lows = df["low"].values
    n = len(df)
    for i in range(window, n - window):
        hi = highs[i]
        lo = lows[i]
        if hi == max(highs[i - window:i + window + 1]):
            pivots.append((i, hi, "high"))
        if lo == min(lows[i - window:i + window + 1]):
            pivots.append((i, lo, "low"))

    pivots.sort(key=lambda x: x[0])
    # Ensure alternation by keeping the most extreme pivot of same type
    filtered = []
    for p in pivots:
        if not filtered:
            filtered.append(p)
            continue
        if p[2] == filtered[-1][2]:
            # Same type: keep more extreme
            if p[2] == "high" and p[1] > filtered[-1][1]:
                filtered[-1] = p
            elif p[2] == "low" and p[1] < filtered[-1][1]:
                filtered[-1] = p
        else:
            filtered.append(p)

    return filtered


HARMONIC_PATTERNS = [
    {
        "name": "Gartley",
        "ab_xa": (0.618, 0.618),
        "bc_ab": (0.382, 0.886),
        "cd_bc": (1.272, 1.618),
        "ad_xa": (0.786, 0.786),
    },
    {
        "name": "Bat",
        "ab_xa": (0.382, 0.500),
        "bc_ab": (0.382, 0.886),
        "cd_bc": (1.618, 2.618),
        "ad_xa": (0.886, 0.886),
    },
    {
        "name": "Alternate Bat",
        "ab_xa": (0.382, 0.382),
        "bc_ab": (0.382, 0.886),
        "cd_bc": (2.000, 3.618),
        "ad_xa": (1.130, 1.130),
    },
    {
        "name": "Butterfly",
        "ab_xa": (0.786, 0.786),
        "bc_ab": (0.382, 0.886),
        "cd_bc": (1.618, 2.240),
        "ad_xa": (1.272, 1.618),
    },
    {
        "name": "Crab",
        "ab_xa": (0.382, 0.618),
        "bc_ab": (0.382, 0.886),
        "cd_bc": (2.240, 3.618),
        "ad_xa": (1.618, 1.618),
    },
    {
        "name": "Deep Crab",
        "ab_xa": (0.886, 0.886),
        "bc_ab": (0.382, 0.886),
        "cd_bc": (2.000, 3.618),
        "ad_xa": (1.618, 1.618),
    },
    {
        "name": "Shark",
        "ab_xa": (1.130, 1.618),
        "bc_ab": (1.618, 2.240),
        "cd_xc": (0.886, 1.130),
    },
    {
        "name": "Cypher",
        "ab_xa": (0.382, 0.618),
        "bc_xa": (1.272, 1.414),
        "cd_xc": (0.786, 0.786),
    },
    {
        "name": "ABCD",
        "bc_ab": (0.382, 0.886),
        "cd_ab": (0.900, 1.130),
    },
]


def _safe_ratio(num, den):
    den = abs(float(den))
    if den <= 0:
        return None
    return abs(float(num)) / den


def _ratio_matches(value, expected_range, tolerance=0.08):
    if value is None:
        return False
    low, high = expected_range
    low = float(low)
    high = float(high)
    if abs(low - high) <= 1e-12:
        return abs(value - low) <= max(low * tolerance, 1e-12)
    return (low * (1 - tolerance)) <= value <= (high * (1 + tolerance))


def _ratio_score(value, expected_range, tolerance=0.08):
    if value is None:
        return 0.0
    low, high = expected_range
    low = float(low)
    high = float(high)
    if abs(low - high) <= 1e-12:
        allowed = max(low * tolerance, 1e-12)
        return max(0.0, 1.0 - abs(value - low) / allowed)
    if low <= value <= high:
        return 1.0
    if value < low:
        allowed = max(low * tolerance, 1e-12)
        return max(0.0, 1.0 - (low - value) / allowed)
    allowed = max(high * tolerance, 1e-12)
    return max(0.0, 1.0 - (value - high) / allowed)


def _harmonic_direction(pivots):
    kinds = [p[2] for p in pivots]
    if kinds == ["low", "high", "low", "high", "low"]:
        return "bullish"
    if kinds == ["high", "low", "high", "low", "high"]:
        return "bearish"
    return None


def _point_line_payload(name, p1, p2, color):
    return {
        "name": name,
        "x1": int(p1[0]),
        "y1": float(p1[1]),
        "x2": int(p2[0]),
        "y2": float(p2[1]),
        "color": color,
    }


def _harmonic_expected_d_prices(pivots, ratios, spec, direction):
    x, a, b, c, d = pivots
    x_price = float(x[1])
    a_price = float(a[1])
    b_price = float(b[1])
    c_price = float(c[1])
    xa = abs(a_price - x_price)
    ab = abs(b_price - a_price)
    bc = abs(c_price - b_price)
    xc = abs(c_price - x_price)
    sign = -1 if direction == "bullish" else 1
    prices = []

    if "ad_xa" in spec:
        low, high = spec["ad_xa"]
        for r in {float(low), float(high)}:
            prices.append(a_price + sign * r * xa)
    if "cd_bc" in spec:
        low, high = spec["cd_bc"]
        for r in {float(low), float(high)}:
            prices.append(c_price + sign * r * bc)
    if "cd_xc" in spec:
        low, high = spec["cd_xc"]
        for r in {float(low), float(high)}:
            prices.append(c_price + sign * r * xc)
    if "cd_ab" in spec:
        low, high = spec["cd_ab"]
        for r in {float(low), float(high)}:
            prices.append(c_price + sign * r * ab)

    if not prices:
        prices = [float(d[1])]
    return min(prices), max(prices)


def _harmonic_trade_levels(pivots, direction):
    x, a, b, c, d = pivots
    x_price = float(x[1])
    c_price = float(c[1])
    d_price = float(d[1])
    cd = abs(c_price - d_price)
    xa = abs(float(a[1]) - x_price)
    buffer = max(xa * 0.025, d_price * 0.002)
    if direction == "bullish":
        stop = min(x_price, d_price) - buffer
        target = d_price + cd * 0.382
        target2 = d_price + cd * 0.618
    else:
        stop = max(x_price, d_price) + buffer
        target = d_price - cd * 0.382
        target2 = d_price - cd * 0.618
    risk = abs(d_price - stop)
    reward = abs(target - d_price)
    return {
        "entry_price": d_price,
        "stop_price": stop,
        "target_price": target,
        "target2_price": target2,
        "risk_reward": (reward / risk) if risk > 0 else None,
    }


def _harmonic_event_from_pivots(df, pivots, spec, tolerance=0.08):
    direction = _harmonic_direction(pivots)
    if direction is None:
        return None

    x, a, b, c, d = pivots
    xa = abs(a[1] - x[1])
    ab = abs(b[1] - a[1])
    bc = abs(c[1] - b[1])
    cd = abs(d[1] - c[1])
    xc = abs(c[1] - x[1])
    ad = abs(d[1] - a[1])
    if min(xa, ab, bc, cd) <= 0:
        return None

    ratios = {
        "ab_xa": _safe_ratio(ab, xa),
        "bc_ab": _safe_ratio(bc, ab),
        "cd_bc": _safe_ratio(cd, bc),
        "ad_xa": _safe_ratio(ad, xa),
        "bc_xa": _safe_ratio(bc, xa),
        "cd_xc": _safe_ratio(cd, xc),
        "cd_ab": _safe_ratio(cd, ab),
    }

    needed = [k for k in spec if k not in {"name"}]
    if not needed:
        return None
    if any(not _ratio_matches(ratios.get(k), spec[k], tolerance) for k in needed):
        return None

    scores = [_ratio_score(ratios.get(k), spec[k], tolerance) for k in needed]
    quality = round(100 * (sum(scores) / len(scores)), 1)
    prz_low, prz_high = _harmonic_expected_d_prices(pivots, ratios, spec, direction)
    d_price = float(d[1])
    row = df.iloc[int(d[0])]
    levels = _harmonic_trade_levels(pivots, direction)
    color = "#00c087" if direction == "bullish" else "#f6465d"

    return {
        "time": df.index[int(d[0])],
        "open": row["open"],
        "high": row["high"],
        "low": row["low"],
        "close": row["close"],
        "type": direction,
        "ratio": quality,
        "quality": quality,
        "strength_percent": quality,
        "crossed": ["XABCD"],
        "pattern": spec["name"],
        "harmonic_ratios": {k: round(v, 3) for k, v in ratios.items() if v is not None},
        "pivots": [
            {"label": label, "index": int(p[0]), "time": df.index[int(p[0])], "price": float(p[1]), "kind": p[2]}
            for label, p in zip(["X", "A", "B", "C", "D"], pivots)
        ],
        "pattern_lines": [
            _point_line_payload("X-A", x, a, "#4fa3ff"),
            _point_line_payload("A-B", a, b, "#ffb74d"),
            _point_line_payload("B-C", b, c, "#4fa3ff"),
            _point_line_payload("C-D", c, d, color),
        ],
        "prz_low": float(prz_low),
        "prz_high": float(prz_high),
        "move_pct": 0.0,
        "reversal_time": None,
        "age_bars": len(df) - 1 - int(d[0]),
        **levels,
    }


def detect_harmonic_patterns(df, lookback_bars=6, pivot_window=3, tolerance=0.08):
    if df is None or df.empty or len(df) < 60:
        return []

    pivots = _fractal_pivots(df, window=pivot_window)
    if len(pivots) < 5:
        pivots = _zigzag_pivots(df["close"], threshold_pct=0.006)
    if len(pivots) < 5:
        return []

    lookback_bars = max(1, int(lookback_bars or 1))
    min_d_idx = max(0, len(df) - lookback_bars)
    best = {}
    for i in range(len(pivots) - 4):
        seq = pivots[i:i + 5]
        if int(seq[-1][0]) < min_d_idx:
            continue
        for spec in HARMONIC_PATTERNS:
            event = _harmonic_event_from_pivots(df, seq, spec, tolerance=tolerance)
            if not event:
                continue
            key = (event["time"], event["pattern"], event["type"])
            if key not in best or event["quality"] > best[key]["quality"]:
                best[key] = event

    results = list(best.values())
    results.sort(key=lambda ev: (ev["time"], ev["quality"], ev["pattern"]), reverse=True)
    return results



def detect_elliott_next_wave_alerts(df, lookback_bars=3):
    """v19 predictive Elliott alert.

    Uses only pivots available up to the current bar. It does NOT claim the next
    wave is known; it scores a setup when a corrective leg is mature and price is
    one confirmation candle away from a likely next impulse.
    """
    if df is None or len(df) < 30: return []
    pivots=_fractal_pivots(df, window=2)
    if len(pivots)<3: return []
    atr=(df['high']-df['low']).rolling(14).mean()
    out=[]; last=len(df)-1; start=max(0,last-max(1,int(lookback_bars))+1)
    for end in range(start,last+1):
        past=[p for p in pivots if p[0] < end]
        if len(past)<3: continue
        p0,p1,p2=past[-3:]
        i0,a,t0=p0; i1,b,t1=p1; i2,c,t2=p2
        close=float(df['close'].iloc[end]); a14=float(atr.iloc[end]) if pd.notna(atr.iloc[end]) else 0.0
        # low-high-higher low: correction may be ending; next candle breaking local micro-high starts wave 3/5
        if (t0,t1,t2)==('low','high','low') and c>a and b>a:
            w=b-a; retr=(b-c)/w if w else 9
            trigger=float(df['high'].iloc[max(i2,end-3):end+1].max())
            dist=(trigger-close)/close if close else 9
            if .30<=retr<=.80 and -0.002<=dist<=max(.006,(a14/close)*1.2 if close else .006):
                out.append({'side':'LONG','idx':end,'ts':df.index[end],'price':close,'trigger':trigger,'pivots':(p0,p1,p2),'retrace':retr,'next_wave':'3/5','state':'ONE-CANDLE-EARLY'})
        if (t0,t1,t2)==('high','low','high') and c<a and b<a:
            w=a-b; retr=(c-b)/w if w else 9
            trigger=float(df['low'].iloc[max(i2,end-3):end+1].min())
            dist=(close-trigger)/close if close else 9
            if .30<=retr<=.80 and -0.002<=dist<=max(.006,(a14/close)*1.2 if close else .006):
                out.append({'side':'SHORT','idx':end,'ts':df.index[end],'price':close,'trigger':trigger,'pivots':(p0,p1,p2),'retrace':retr,'next_wave':'3/5','state':'ONE-CANDLE-EARLY'})
    # one alert per timestamp/side
    uniq={}
    for x in out: uniq[(x['ts'],x['side'])]=x
    return list(uniq.values())

def detect_elliott_wave3_signals(
    df,
    min_move=0.01,
    retrace_min=0.382,
    retrace_max=0.786,
    wave3_ratio_min=1.0,
):
    pivots = _zigzag_pivots(df["close"], threshold_pct=min_move)
    signals = []

    for i in range(len(pivots) - 3):
        p0, p1, p2, p3 = pivots[i:i + 4]
        idx0, price0, type0 = p0
        idx1, price1, type1 = p1
        idx2, price2, type2 = p2
        idx3, price3, type3 = p3

        # Long wave 3 start: low -> high -> higher low -> higher high
        if type0 == "low" and type1 == "high" and type2 == "low" and type3 == "high":
            wave1 = price1 - price0
            wave2 = price1 - price2
            wave3 = price3 - price2
            if wave1 <= 0:
                continue
            retrace = wave2 / wave1
            ext = wave3 / wave1
            if (
                price2 > price0
                and price3 > price1
                and wave1 >= price0 * min_move
                and retrace_min <= retrace <= retrace_max
                and ext >= wave3_ratio_min
            ):
                signals.append(
                    {
                        "side": "LONG",
                        "idx": idx2,
                        "ts": df.index[idx2],
                        "price": price2,
                        "pivots": (p0, p1, p2, p3),
                        "retrace": retrace,
                        "ext": ext,
                    }
                )

        # Short wave 3 start: high -> low -> lower high -> lower low
        if type0 == "high" and type1 == "low" and type2 == "high" and type3 == "low":
            wave1 = price0 - price1
            wave2 = price2 - price1
            wave3 = price2 - price3
            if wave1 <= 0:
                continue
            retrace = wave2 / wave1
            ext = wave3 / wave1
            if (
                price2 < price0
                and price3 < price1
                and wave1 >= price0 * min_move
                and retrace_min <= retrace <= retrace_max
                and ext >= wave3_ratio_min
            ):
                signals.append(
                    {
                        "side": "SHORT",
                        "idx": idx2,
                        "ts": df.index[idx2],
                        "price": price2,
                        "pivots": (p0, p1, p2, p3),
                        "retrace": retrace,
                        "ext": ext,
                    }
                )

    return signals


def detect_elliott_impulses(
    df,
    min_move=None,
    retrace2_min=0.50,
    retrace2_max=0.618,
    retrace4_min=0.236,
    retrace4_max=0.50,
    wave3_ratio_min=1.272,
    wave5_ratio_min=0.618,
):
    if min_move is None:
        pivots = _fractal_pivots(df, window=3)
    else:
        pivots = _zigzag_pivots(df["close"], threshold_pct=min_move)
    impulses = []

    for i in range(len(pivots) - 5):
        p0, p1, p2, p3, p4, p5 = pivots[i:i + 6]
        idx0, price0, type0 = p0
        idx1, price1, type1 = p1
        idx2, price2, type2 = p2
        idx3, price3, type3 = p3
        idx4, price4, type4 = p4
        idx5, price5, type5 = p5

        # Bullish impulse: low, high, low, high, low, high
        if (type0, type1, type2, type3, type4, type5) == ("low", "high", "low", "high", "low", "high"):
            w1 = price1 - price0
            w2 = price1 - price2
            w3 = price3 - price2
            w4 = price3 - price4
            w5 = price5 - price4
            if w1 <= 0 or w3 <= 0 or w5 <= 0:
                continue

            retr2 = w2 / w1
            retr4 = w4 / w3
            ext3 = w3 / w1
            ext5 = w5 / w1

            if (
                (min_move is None or w1 >= price0 * min_move)
                and price2 > price0
                and price3 > price1
                and price4 > price1  # wave4 does not overlap wave1
                and retrace2_min <= retr2 <= retrace2_max
                and retrace4_min <= retr4 <= retrace4_max
                and ext3 >= wave3_ratio_min
                and ext5 >= wave5_ratio_min
                and w3 >= min(w1, w5)
            ):
                impulses.append(
                    {
                        "side": "LONG",
                        "start_idx": idx0,
                        "start_price": price0,
                        "end_idx": idx5,
                        "end_price": price5,
                        "waves": [
                            (1, idx1, price1),
                            (2, idx2, price2),
                            (3, idx3, price3),
                            (4, idx4, price4),
                            (5, idx5, price5),
                        ],
                        "metrics": {
                            "retr2": retr2,
                            "retr4": retr4,
                            "ext3": ext3,
                            "ext5": ext5,
                        },
                    }
                )

        # Bearish impulse: high, low, high, low, high, low
        if (type0, type1, type2, type3, type4, type5) == ("high", "low", "high", "low", "high", "low"):
            w1 = price0 - price1
            w2 = price2 - price1
            w3 = price2 - price3
            w4 = price4 - price3
            w5 = price4 - price5
            if w1 <= 0 or w3 <= 0 or w5 <= 0:
                continue

            retr2 = w2 / w1
            retr4 = w4 / w3
            ext3 = w3 / w1
            ext5 = w5 / w1

            if (
                (min_move is None or w1 >= price0 * min_move)
                and price2 < price0
                and price3 < price1
                and price4 < price1  # wave4 does not overlap wave1
                and retrace2_min <= retr2 <= retrace2_max
                and retrace4_min <= retr4 <= retrace4_max
                and ext3 >= wave3_ratio_min
                and ext5 >= wave5_ratio_min
                and w3 >= min(w1, w5)
            ):
                impulses.append(
                    {
                        "side": "SHORT",
                        "start_idx": idx0,
                        "start_price": price0,
                        "end_idx": idx5,
                        "end_price": price5,
                        "waves": [
                            (1, idx1, price1),
                            (2, idx2, price2),
                            (3, idx3, price3),
                            (4, idx4, price4),
                            (5, idx5, price5),
                        ],
                        "metrics": {
                            "retr2": retr2,
                            "retr4": retr4,
                            "ext3": ext3,
                            "ext5": ext5,
                        },
                    }
                )

    return impulses


def detect_elliott_impulses_loose(df):
    pivots = _fractal_pivots(df, window=3)
    impulses = []
    for i in range(len(pivots) - 5):
        p0, p1, p2, p3, p4, p5 = pivots[i:i + 6]
        idx0, price0, type0 = p0
        idx1, price1, type1 = p1
        idx2, price2, type2 = p2
        idx3, price3, type3 = p3
        idx4, price4, type4 = p4
        idx5, price5, type5 = p5

        if (type0, type1, type2, type3, type4, type5) == ("low", "high", "low", "high", "low", "high"):
            if price2 > price0 and price3 > price1 and price5 > price3:
                impulses.append(
                    {
                        "side": "LONG",
                        "start_idx": idx0,
                        "start_price": price0,
                        "end_idx": idx5,
                        "end_price": price5,
                        "waves": [
                            (1, idx1, price1),
                            (2, idx2, price2),
                            (3, idx3, price3),
                            (4, idx4, price4),
                            (5, idx5, price5),
                        ],
                    }
                )

        if (type0, type1, type2, type3, type4, type5) == ("high", "low", "high", "low", "high", "low"):
            if price2 < price0 and price3 < price1 and price5 < price3:
                impulses.append(
                    {
                        "side": "SHORT",
                        "start_idx": idx0,
                        "start_price": price0,
                        "end_idx": idx5,
                        "end_price": price5,
                        "waves": [
                            (1, idx1, price1),
                            (2, idx2, price2),
                            (3, idx3, price3),
                            (4, idx4, price4),
                            (5, idx5, price5),
                        ],
                    }
                )

    return impulses


def detect_elliott_pre_signals(
    df,
    min_move=0.005,
    retrace2_min=0.50,
    retrace2_max=0.618,
    lookback_bars=1,
):
    pivots = _zigzag_pivots(df["close"], threshold_pct=min_move)
    if len(pivots) < 2:
        return []

    last_idx = len(df) - 1
    start_idx = max(0, last_idx - max(1, int(lookback_bars)) + 1)

    signals = []
    for i in range(1, len(pivots)):
        p0 = pivots[i - 1]
        p1 = pivots[i]
        idx0, price0, type0 = p0
        idx1, price1, type1 = p1
        if idx1 < start_idx:
            continue

        if type0 == "low" and type1 == "high":
            signals.append(
                {
                    "side": "LONG",
                    "ts": df.index[idx1],
                    "price": price1,
                    "idx": idx1,
                    "pivot0": p0,
                    "pivot1": p1,
                }
            )
        elif type0 == "high" and type1 == "low":
            signals.append(
                {
                    "side": "SHORT",
                    "ts": df.index[idx1],
                    "price": price1,
                    "idx": idx1,
                    "pivot0": p0,
                    "pivot1": p1,
                }
            )

    return signals


def build_wave3_signals(df, impulses):
    signals = []
    for imp in impulses:
        waves = imp.get("waves", [])
        if len(waves) < 2:
            continue
        w2 = waves[1]
        signals.append(
            {
                "side": imp["side"],
                "ts": df.index[w2[1]],
                "price": w2[2],
                "metrics": imp.get("metrics"),
                "impulse": imp,
            }
        )
    return signals


def filter_live_signals(df, signals, lookback_bars=3):
    if not signals:
        return []
    last_idx = len(df) - 1
    live = []
    for s in signals:
        try:
            idx = df.index.get_loc(s["ts"])
        except Exception:
            continue
        if last_idx - idx <= lookback_bars:
            live.append(s)
    return live


def _parse_signal_times_arg(value):
    if not value:
        return None
    raw = value.strip()
    if not raw:
        return None
    parts = [p.strip() for p in raw.split(",") if p.strip()]
    out = []
    for p in parts:
        try:
            ts = pd.to_datetime(p)
            if getattr(ts, "tzinfo", None) is not None:
                ts = ts.tz_localize(None)
            out.append(ts)
        except Exception:
            continue
    return out if out else None


def filter_impulses_by_wave2_times(df, impulses, signal_times):
    if not impulses or not signal_times:
        return impulses
    time_set = {pd.Timestamp(t) for t in signal_times}
    out = []
    for imp in impulses:
        waves = imp.get("waves", [])
        if len(waves) < 2:
            continue
        w2 = waves[1]
        ts = df.index[w2[1]]
        if ts in time_set:
            out.append(imp)
            continue
        # allow +/-1 bar tolerance
        try:
            idx = df.index.get_loc(ts)
        except Exception:
            continue
        matched = False
        for t in time_set:
            try:
                tidx = df.index.get_loc(t)
            except Exception:
                continue
            if abs(idx - tidx) <= 1:
                matched = True
                break
        if matched:
            out.append(imp)
    return out


def filter_impulses_recent(df, impulses, lookback_bars=3):
    if not impulses or lookback_bars <= 0:
        return impulses
    signals = build_wave3_signals(df, impulses)
    live = filter_live_signals(df, signals, lookback_bars=lookback_bars)
    times = [s["ts"] for s in live]
    return filter_impulses_by_wave2_times(df, impulses, times)


def filter_symbols_by_categories(symbols, categories):
    if not symbols or not categories:
        return symbols
    cats = set(categories)
    keywords = {
        "metals": ["GOLD", "SILVER", "XAU", "XAG"],
        "oil": ["OIL", "WTI", "BRENT", "USOIL", "UKOIL", "CL"],
        "stock": [
            "AAPL", "TSLA", "AMZN", "MSFT", "GOOG", "META", "NFLX", "NVDA", "BABA",
            "ORCL", "INTC", "AMD", "UBER", "COIN",
        ],
        "stocks": [
            "AAPL", "TSLA", "AMZN", "MSFT", "GOOG", "META", "NFLX", "NVDA", "BABA",
            "ORCL", "INTC", "AMD", "UBER", "COIN",
        ],
        "future": [],
        "all": [],
    }
    out = []
    for sym in symbols:
        s = sym.upper()
        matched = False
        for cat in cats:
            for kw in keywords.get(cat, []):
                if kw in s:
                    matched = True
                    break
            if matched:
                break
        if matched:
            out.append(sym)
    return out


def _full_body_break(row, line_value, direction, min_body_ratio=0.7, body_portion=0.30):
    open_p = row["open"]
    close_p = row["close"]
    high = row["high"]
    low = row["low"]
    info = analyze_candle(open_p, high, low, close_p)
    if not info["is_full_body"] or info["ratio"] < min_body_ratio:
        return False
    body = abs(close_p - open_p)
    if body <= 0:
        return False
    if direction == "SHORT":
        if info["type"] != "bearish":
            return False
        if not (open_p > line_value and close_p < line_value):
            return False
        body_below = line_value - close_p
        return body_below >= body_portion * body
    else:
        if info["type"] != "bullish":
            return False
        if not (open_p < line_value and close_p > line_value):
            return False
        body_above = close_p - line_value
        return body_above >= body_portion * body


def _cross_down(series_fast, series_slow, idx):
    if idx <= 0:
        return False
    return series_fast.iloc[idx] < series_slow.iloc[idx] and series_fast.iloc[idx - 1] >= series_slow.iloc[idx - 1]


def _cross_up(series_fast, series_slow, idx):
    if idx <= 0:
        return False
    return series_fast.iloc[idx] > series_slow.iloc[idx] and series_fast.iloc[idx - 1] <= series_slow.iloc[idx - 1]


def _nearest_index(idx, ts):
    try:
        if ts in idx:
            return ts
    except Exception:
        pass
    try:
        pos = idx.get_indexer([ts], method="nearest")[0]
        if pos >= 0:
            return idx[pos]
    except Exception:
        return None
    return None


def backtest_blackline_strategy(
    symbol="SILVERUSDT.P",
    side="SHORT",
    limit=100,
    days=30,
    verbose=False,
    return_df=False,
    mode="full",
):
    # Load 5m data (expand days until enough signals or max)
    max_days = 365
    resolved = resolve_symbol(symbol) or symbol
    df5 = pd.DataFrame()
    while days <= max_days:
        df5 = fetch_last_days_tf(resolved, days=days, timeframe="5m", extra_days=2, verbose=verbose)
        if df5.empty:
            result = ([], {"total": 0, "wins": 0, "stops": 0, "open": 0})
            return (*result, df5) if return_df else result
        df5 = compute_indicators(df5)
        signals = []
        stage1_count = 0
        stage2_count = 0
        stage3_count = 0
        for i in range(1, len(df5)):
            row = df5.iloc[i]
            black = row["dema_264"]
            white = row["ema_264"]
            if side == "SHORT":
                if not (black > white):
                    continue
                if not _full_body_break(row, black, "SHORT"):
                    continue
                stage1_count += 1
                # stage 1: full-body break of black line from above
                cross_idx = None
                # stage 2 can be already active at/after full-body candle
                if df5["ema_27"].iloc[i] < df5["ema_67"].iloc[i]:
                    cross_idx = i
                else:
                    for j in range(i + 1, len(df5)):
                        if _cross_down(df5["ema_27"], df5["ema_67"], j):
                            cross_idx = j
                            break
                if cross_idx is None:
                    if mode == "stage1":
                        signals.append({"entry_idx": i, "fb_idx": i, "ema_idx": i})
                    continue
                stage2_count += 1
                # stage 2: black crosses below white and closes below white (black/white, not price)
                ok_idx = None
                for k in range(cross_idx, len(df5)):
                    if _cross_down(df5["dema_264"], df5["ema_264"], k):
                        if df5["dema_264"].iloc[k] < df5["ema_264"].iloc[k]:
                            ok_idx = k
                            break
                if ok_idx is None:
                    if mode == "stage1":
                        signals.append({"entry_idx": i, "fb_idx": i, "ema_idx": cross_idx})
                    continue
                stage3_count += 1
                if mode == "stage1":
                    signals.append({"entry_idx": i, "fb_idx": i, "ema_idx": cross_idx})
                else:
                    signals.append({"entry_idx": ok_idx, "fb_idx": i, "ema_idx": cross_idx})
            else:
                if not (black < white):
                    continue
                if not _full_body_break(row, black, "LONG"):
                    continue
                stage1_count += 1
                cross_idx = None
                if df5["ema_27"].iloc[i] > df5["ema_67"].iloc[i]:
                    cross_idx = i
                else:
                    for j in range(i + 1, len(df5)):
                        if _cross_up(df5["ema_27"], df5["ema_67"], j):
                            cross_idx = j
                            break
                if cross_idx is None:
                    if mode == "stage1":
                        signals.append({"entry_idx": i, "fb_idx": i, "ema_idx": i})
                    continue
                stage2_count += 1
                ok_idx = None
                for k in range(cross_idx, len(df5)):
                    if _cross_up(df5["dema_264"], df5["ema_264"], k):
                        if df5["dema_264"].iloc[k] > df5["ema_264"].iloc[k]:
                            ok_idx = k
                            break
                if ok_idx is None:
                    if mode == "stage1":
                        signals.append({"entry_idx": i, "fb_idx": i, "ema_idx": cross_idx})
                    continue
                stage3_count += 1
                if mode == "stage1":
                    signals.append({"entry_idx": i, "fb_idx": i, "ema_idx": cross_idx})
                else:
                    signals.append({"entry_idx": ok_idx, "fb_idx": i, "ema_idx": cross_idx})
        if len(signals) >= limit or days >= max_days:
            break
        days *= 2

    if not signals:
        result = (
            [],
            {
                "total": 0,
                "wins": 0,
                "stops": 0,
                "open": 0,
                "searched_days": days,
                "stage1": stage1_count if "stage1_count" in locals() else 0,
                "stage2": stage2_count if "stage2_count" in locals() else 0,
                "stage3": stage3_count if "stage3_count" in locals() else 0,
            },
        )
        return (*result, df5) if return_df else result

    signals = signals[-limit:]

    # Build 30m + 4h from 5m
    df30 = (
        df5.resample("30min")
        .agg({"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"})
        .dropna()
    )
    df4h = (
        df5.resample("4h")
        .agg({"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"})
        .dropna()
    )
    df30 = compute_indicators(df30)
    df4h = compute_indicators(df4h)

    # Align 30m black line and 4h yellow line to 5m
    black_30 = df30["dema_264"].reindex(df5.index, method="ffill")
    yellow_4h = df4h["ema_67"].reindex(df5.index, method="ffill")

    trades = []
    for sig in signals:
        idx = sig["entry_idx"]
        fb_idx = sig["fb_idx"]
        ema_idx = sig["ema_idx"]
        entry_time = df5.index[idx]
        entry_price = df5.iloc[idx]["close"]
        fb_time = df5.index[fb_idx]
        ema_time = df5.index[ema_idx]

        # Stop is based on the full-body break candle (first stage)
        stop_ref_idx = fb_idx
        stop_raw = df5.iloc[stop_ref_idx]["high"] if side == "SHORT" else df5.iloc[stop_ref_idx]["low"]
        stop_price = stop_raw * (1.001 if side == "SHORT" else 0.999)

        exit_time = None
        exit_price = None
        exit_reason = None

        # Track MFE for TP steps
        max_fav = entry_price
        min_fav = entry_price

        for j in range(idx + 1, len(df5)):
            row = df5.iloc[j]
            high = row["high"]
            low = row["low"]
            target_line = yellow_4h.iloc[j]

            if side == "SHORT":
                min_fav = min(min_fav, low)
                # stop first (conservative)
                if high >= stop_price:
                    exit_time = df5.index[j]
                    exit_price = stop_price
                    exit_reason = "STOP"
                    break
                if _cross_up(df5["dema_264"], df5["ema_264"], j):
                    exit_time = df5.index[j]
                    exit_price = df5.iloc[j]["close"]
                    exit_reason = "BLACK_WHITE_REV"
                    break
                if low <= target_line:
                    exit_time = df5.index[j]
                    exit_price = target_line
                    exit_reason = "TARGET"
                    break
            else:
                max_fav = max(max_fav, high)
                if low <= stop_price:
                    exit_time = df5.index[j]
                    exit_price = stop_price
                    exit_reason = "STOP"
                    break
                if _cross_down(df5["dema_264"], df5["ema_264"], j):
                    exit_time = df5.index[j]
                    exit_price = df5.iloc[j]["close"]
                    exit_reason = "BLACK_WHITE_REV"
                    break
                if high >= target_line:
                    exit_time = df5.index[j]
                    exit_price = target_line
                    exit_reason = "TARGET"
                    break

        if exit_time is None:
            exit_time = df5.index[-1]
            exit_price = df5.iloc[-1]["close"]
            exit_reason = "OPEN"

        # entry2 (30m black line touch within 0.1%)
        entry2_time = None
        entry2_price = None
        black_tol = 0.001
        for t in df30.index:
            if t <= entry_time or t > exit_time:
                continue
            b = df30.loc[t, "dema_264"]
            r = df30.loc[t]
            if r["low"] <= b * (1 + black_tol) and r["high"] >= b * (1 - black_tol):
                entry2_time = t
                entry2_price = b
                break

        # TP steps
        if side == "SHORT":
            move = (entry_price / min_fav - 1) if min_fav > 0 else 0
        else:
            move = (max_fav / entry_price - 1)
        tp_steps = int(move // 0.02) if move > 0 else 0

        pnl_pct = (entry_price / exit_price - 1) * 100 if side == "SHORT" else (exit_price / entry_price - 1) * 100

        if mode == "stage1":
            trades.append(
                {
                    "side": side,
                    "entry_time": fb_time,
                    "entry_price": df5.loc[fb_time, "close"],
                    "entry2_time": None,
                    "entry2_price": None,
                    "stop_price": stop_price,
                    "exit_time": fb_time,
                    "exit_price": df5.loc[fb_time, "close"],
                    "exit_reason": "STAGE1",
                    "tp_steps": 0,
                    "pnl_pct": 0.0,
                    "full_body_time": fb_time,
                    "ema_cross_time": ema_time,
                }
            )
        else:
            trades.append(
                {
                    "side": side,
                    "entry_time": entry_time,
                    "entry_price": entry_price,
                    "entry2_time": entry2_time,
                    "entry2_price": entry2_price,
                    "stop_price": stop_price,
                    "exit_time": exit_time,
                    "exit_price": exit_price,
                    "exit_reason": exit_reason,
                    "tp_steps": tp_steps,
                    "pnl_pct": pnl_pct,
                    "full_body_time": fb_time,
                    "ema_cross_time": ema_time,
                }
            )

    wins = sum(1 for t in trades if t["exit_reason"] == "TARGET")
    stops = sum(1 for t in trades if t["exit_reason"] == "STOP")
    open_cnt = sum(1 for t in trades if t["exit_reason"] == "OPEN")
    summary = {
        "total": len(trades),
        "wins": wins,
        "stops": stops,
        "open": open_cnt,
        "searched_days": days,
        "stage1": stage1_count,
        "stage2": stage2_count,
        "stage3": stage3_count,
    }
    return (trades, summary, df5) if return_df else (trades, summary)


def plot_blackline_trades(df5, trades, count=10, pad_bars=40, title_prefix="Blackline"):
    if df5 is None or df5.empty or not trades:
        return

    figs = []
    for i, t in enumerate(trades[:count], 1):
        entry_time = _nearest_index(df5.index, t["entry_time"])
        if entry_time is None:
            continue
        entry_idx = df5.index.get_loc(entry_time)
        exit_time = _nearest_index(df5.index, t["exit_time"]) or df5.index[min(len(df5) - 1, entry_idx + 50)]
        exit_idx = df5.index.get_loc(exit_time)

        start = max(0, entry_idx - pad_bars)
        end = min(len(df5) - 1, exit_idx + pad_bars)
        sub = df5.iloc[start:end + 1].copy()

        entry = pd.Series(index=sub.index, dtype=float)
        exit_s = pd.Series(index=sub.index, dtype=float)
        stop_s = pd.Series(index=sub.index, dtype=float)
        entry2 = pd.Series(index=sub.index, dtype=float)

        entry.loc[entry_time] = t["entry_price"]
        exit_s.loc[exit_time] = t["exit_price"]
        stop_s.loc[exit_time] = t["stop_price"]
        if t.get("entry2_time") is not None:
            entry2_time = _nearest_index(sub.index, t["entry2_time"])
            if entry2_time is not None:
                entry2.loc[entry2_time] = t["entry2_price"]
        fb_s = pd.Series(index=sub.index, dtype=float)
        if t.get("full_body_time") is not None:
            fb_time = _nearest_index(sub.index, t["full_body_time"])
            if fb_time is not None:
                fb_s.loc[fb_time] = sub.loc[fb_time, "close"]

        addplots = build_addplots(sub)
        addplots.append(
            mpf.make_addplot(
                entry,
                type="scatter",
                marker="^" if t["side"] == "LONG" else "v",
                markersize=120,
                color="#00c087" if t["side"] == "LONG" else "#f6465d",
            )
        )
        addplots.append(
            mpf.make_addplot(exit_s, type="scatter", marker="x", markersize=100, color="#ffffff")
        )
        addplots.append(
            mpf.make_addplot(stop_s, type="scatter", marker="X", markersize=90, color="#ffb74d")
        )
        if entry2.dropna().size > 0:
            addplots.append(
                mpf.make_addplot(entry2, type="scatter", marker="o", markersize=80, color="#4fa3ff")
            )
        if fb_s.dropna().size > 0:
            addplots.append(
                mpf.make_addplot(fb_s, type="scatter", marker="*", markersize=140, color="#ffd400")
            )

        title = f"{title_prefix} #{i} | {t['side']} | {entry_time:%m-%d %H:%M}"
        fig, axes = mpf.plot(
            sub,
            type="candle",
            style=build_style(),
            addplot=addplots,
            title=title,
            volume=True,
            mav=(),
            warn_too_much_data=50000,
            returnfig=True,
            figsize=(12, 6),
        )
        draw_overlay(axes[0], sub.iloc[-1])
        entry2_txt = (
            f"{t['entry2_price']:.6f}" if t.get("entry2_price") is not None else "None"
        )
        info = (
            f"Entry: {t['entry_price']:.6f}\n"
            f"Entry2: {entry2_txt}\n"
            f"Stop: {t['stop_price']:.6f}\n"
            f"Exit: {t['exit_price']:.6f}\n"
            f"PnL: {t['pnl_pct']:+.2f}%"
        )
        axes[0].text(
            0.01,
            0.98,
            info,
            transform=axes[0].transAxes,
            va="top",
            ha="left",
            color="#dddddd",
            fontsize=9,
            bbox=dict(boxstyle="round", facecolor="#111111", edgecolor="#333333", alpha=0.8),
        )
        figs.append(fig)
    return figs


def _find_blackline_signals(df5, side, scan_start=0, max_wait=200):
    signals = []
    for i in range(max(1, scan_start), len(df5)):
        row = df5.iloc[i]
        black = row["dema_264"]
        white = row["ema_264"]
        if side == "SHORT":
            if not (black > white):
                continue
            if not _full_body_break(row, black, "SHORT"):
                continue
            cross_idx = None
            for j in range(i + 1, min(len(df5), i + max_wait)):
                if _cross_down(df5["ema_27"], df5["ema_67"], j):
                    cross_idx = j
                    break
            if cross_idx is None:
                continue
            ok_idx = None
            for k in range(cross_idx, min(len(df5), cross_idx + max_wait)):
                if _cross_down(df5["dema_264"], df5["ema_264"], k):
                    if df5["dema_264"].iloc[k] < df5["ema_264"].iloc[k]:
                        ok_idx = k
                        break
            if ok_idx is None:
                continue
            signals.append(ok_idx)
        else:
            if not (black < white):
                continue
            if not _full_body_break(row, black, "LONG"):
                continue
            cross_idx = None
            for j in range(i + 1, min(len(df5), i + max_wait)):
                if _cross_up(df5["ema_27"], df5["ema_67"], j):
                    cross_idx = j
                    break
            if cross_idx is None:
                continue
            ok_idx = None
            for k in range(cross_idx, min(len(df5), cross_idx + max_wait)):
                if _cross_up(df5["dema_264"], df5["ema_264"], k):
                    if df5["dema_264"].iloc[k] > df5["ema_264"].iloc[k]:
                        ok_idx = k
                        break
            if ok_idx is None:
                continue
            signals.append(ok_idx)
    return signals


def _last_blackwhite_cross(df5, side, window=500):
    start = max(1, len(df5) - window)
    last_idx = None
    for i in range(start, len(df5)):
        if side == "SHORT":
            if _cross_down(df5["dema_264"], df5["ema_264"], i):
                last_idx = i
        else:
            if _cross_up(df5["dema_264"], df5["ema_264"], i):
                last_idx = i
    return last_idx


def plot_blackline_snapshot(df5, title, markers=None, tail_bars=300, note=None):
    if df5 is None or df5.empty:
        return None
    sub = df5.tail(tail_bars).copy()
    addplots = build_addplots(sub)
    markers = markers or []
    for m in markers:
        t = _nearest_index(sub.index, m.get("time"))
        if t is None:
            continue
        s = pd.Series(index=sub.index, dtype=float)
        s.loc[t] = m.get("price")
        addplots.append(
            mpf.make_addplot(
                s,
                type="scatter",
                marker=m.get("marker", "o"),
                markersize=m.get("size", 120),
                color=m.get("color", "#ffffff"),
            )
        )
    fig, axes = mpf.plot(
        sub,
        type="candle",
        style=build_style(),
        addplot=addplots,
        title=title,
        volume=True,
        mav=(),
        warn_too_much_data=50000,
        returnfig=True,
        figsize=(12, 6),
    )
    draw_overlay(axes[0], sub.iloc[-1])
    if note:
        axes[0].text(
            0.01,
            0.98,
            note,
            transform=axes[0].transAxes,
            va="top",
            ha="left",
            color="#dddddd",
            fontsize=9,
            bbox=dict(boxstyle="round", facecolor="#111111", edgecolor="#333333", alpha=0.8),
        )
    plt.close(fig)
    return fig


def _reversal_candle(row, expected_type):
    info = analyze_candle(row["open"], row["high"], row["low"], row["close"])
    return info["type"] == expected_type and info["ratio"] >= 0.5


def _three_line_series(df):
    return {
        "EMA27": df["ema_27"],
        "EMA67": df["ema_67"],
        "BLACK": df["dema_264"],
        "RED": df["ema_130"],
        "SMMA34": df["smma_34"],
        "WHITE": df["ema_264"],
    }


def _three_line_event_at(df, index_pos, lines):
    row = df.iloc[index_pos]
    info = analyze_candle(row["open"], row["high"], row["low"], row["close"])
    if not info["is_full_body"]:
        return None

    low_body = min(row["open"], row["close"])
    high_body = max(row["open"], row["close"])
    crossed = []
    for name, series in lines.items():
        val = series.iloc[index_pos]
        if pd.isna(val):
            continue
        if low_body <= val <= high_body:
            crossed.append(name)
    if len(crossed) < 3:
        return None

    dir_type = info["type"]
    rev_type = "bearish" if dir_type == "bullish" else "bullish"
    max_high = row["high"]
    min_low = row["low"]
    rev_idx = None
    for j in range(index_pos + 1, len(df)):
        r = df.iloc[j]
        max_high = max(max_high, r["high"])
        min_low = min(min_low, r["low"])
        if _reversal_candle(r, rev_type):
            rev_idx = j
            break

    if dir_type == "bullish":
        move_pct = (max_high - row["close"]) / row["close"] * 100
    else:
        move_pct = (row["close"] - min_low) / row["close"] * 100

    return {
        "time": df.index[index_pos],
        "open": row["open"],
        "high": row["high"],
        "low": row["low"],
        "close": row["close"],
        "type": dir_type,
        "ratio": info["ratio"],
        "strength_percent": info["strength_percent"],
        "crossed": crossed,
        "move_pct": move_pct,
        "reversal_time": df.index[rev_idx] if rev_idx is not None else None,
        "age_bars": len(df) - 1 - index_pos,
    }


def _line_crossed(prev_a, curr_a, prev_b, curr_b):
    if pd.isna(prev_a) or pd.isna(curr_a) or pd.isna(prev_b) or pd.isna(curr_b):
        return None
    if prev_a <= prev_b and curr_a > curr_b:
        return "bullish"
    if prev_a >= prev_b and curr_a < curr_b:
        return "bearish"
    return None


def _moving_line_cross_event_at(
    df,
    index_pos,
    lines,
    source_name,
    source_col,
    target_names,
    min_crosses=None,
):
    if index_pos <= 0:
        return None
    source_prev = df[source_col].iloc[index_pos - 1]
    source_now = df[source_col].iloc[index_pos]
    crossed = []
    directions = []
    for name in target_names:
        series = lines[name]
        direction = _line_crossed(
            source_prev,
            source_now,
            series.iloc[index_pos - 1],
            series.iloc[index_pos],
        )
        if direction is None:
            if min_crosses is None:
                return None
            continue
        crossed.append(name)
        directions.append(direction)
    if min_crosses is not None and len(crossed) < min_crosses:
        return None
    if not directions or len(set(directions)) != 1:
        return None

    row = df.iloc[index_pos]
    info = analyze_candle(row["open"], row["high"], row["low"], row["close"])
    return {
        "time": df.index[index_pos],
        "open": row["open"],
        "high": row["high"],
        "low": row["low"],
        "close": row["close"],
        "type": directions[0],
        "ratio": info["ratio"],
        "strength_percent": info["strength_percent"],
        "crossed": crossed,
        "source_line": source_name,
        "move_pct": 0.0,
        "reversal_time": None,
        "age_bars": len(df) - 1 - index_pos,
    }


def _purple_cross_all_event_at(df, index_pos, lines):
    return _moving_line_cross_event_at(
        df,
        index_pos,
        lines,
        source_name="EMA27",
        source_col="ema_27",
        target_names=[name for name in lines.keys() if name != "EMA27"],
    )


def _purple_full_body_break_event_at(df, index_pos, lines):
    row = df.iloc[index_pos]
    purple = lines["EMA27"].iloc[index_pos]
    info = analyze_candle(row["open"], row["high"], row["low"], row["close"])
    if pd.isna(purple) or not info["is_full_body"]:
        return None
    low_body = min(row["open"], row["close"])
    high_body = max(row["open"], row["close"])
    if not (low_body <= purple <= high_body):
        return None
    if row["close"] > row["open"] and not (row["open"] < purple < row["close"]):
        return None
    if row["close"] < row["open"] and not (row["close"] < purple < row["open"]):
        return None
    row_type = "bullish" if row["close"] > row["open"] else "bearish"
    return {
        "time": df.index[index_pos],
        "open": row["open"],
        "high": row["high"],
        "low": row["low"],
        "close": row["close"],
        "type": row_type,
        "ratio": info["ratio"],
        "strength_percent": info["strength_percent"],
        "crossed": ["EMA27"],
        "move_pct": 0.0,
        "reversal_time": None,
        "age_bars": len(df) - 1 - index_pos,
    }


def _black_cross_white_event_at(df, index_pos, lines):
    return _moving_line_cross_event_at(
        df,
        index_pos,
        lines,
        source_name="BLACK",
        source_col="dema_264",
        target_names=["WHITE"],
    )


def _white_full_body_break_clustered_event_at(df, index_pos, lines):
    row = df.iloc[index_pos]
    white = lines["WHITE"].iloc[index_pos]
    info = analyze_candle(row["open"], row["high"], row["low"], row["close"])
    if pd.isna(white) or not info["is_full_body"]:
        return None
    low_body = min(row["open"], row["close"])
    high_body = max(row["open"], row["close"])
    if not (low_body <= white <= high_body):
        return None
    if row["close"] > row["open"] and not (row["open"] < white < row["close"]):
        return None
    if row["close"] < row["open"] and not (row["close"] < white < row["open"]):
        return None

    other_vals = []
    for name, series in lines.items():
        if name == "WHITE":
            continue
        val = series.iloc[index_pos]
        if pd.isna(val):
            return None
        other_vals.append(val)
    all_above = all(v > white for v in other_vals)
    all_below = all(v < white for v in other_vals)
    if not (all_above or all_below):
        return None

    row_type = "bullish" if row["close"] > row["open"] else "bearish"
    return {
        "time": df.index[index_pos],
        "open": row["open"],
        "high": row["high"],
        "low": row["low"],
        "close": row["close"],
        "type": row_type,
        "ratio": info["ratio"],
        "strength_percent": info["strength_percent"],
        "crossed": ["WHITE"],
        "line_alignment": "above_white" if all_above else "below_white",
        "move_pct": 0.0,
        "reversal_time": None,
        "age_bars": len(df) - 1 - index_pos,
    }


def _purple_full_body_then_yellow_cross_event_at(df, index_pos, lines, break_lookback=80):
    if index_pos <= 0:
        return None
    cross_dir = _line_crossed(
        df["ema_27"].iloc[index_pos - 1],
        df["ema_27"].iloc[index_pos],
        df["ema_67"].iloc[index_pos - 1],
        df["ema_67"].iloc[index_pos],
    )
    if cross_dir is None:
        return None

    start = max(0, index_pos - break_lookback)
    break_event = None
    for j in range(index_pos - 1, start - 1, -1):
        ev = _purple_full_body_break_event_at(df, j, lines)
        if ev and ev["type"] == cross_dir:
            break_event = ev
            break
    if break_event is None:
        return None

    row = df.iloc[index_pos]
    info = analyze_candle(row["open"], row["high"], row["low"], row["close"])
    return {
        "time": df.index[index_pos],
        "open": row["open"],
        "high": row["high"],
        "low": row["low"],
        "close": row["close"],
        "type": cross_dir,
        "ratio": info["ratio"],
        "strength_percent": info["strength_percent"],
        "crossed": ["EMA27", "EMA67"],
        "full_body_time": break_event["time"],
        "full_body_ratio": break_event["ratio"],
        "move_pct": 0.0,
        "reversal_time": None,
        "age_bars": len(df) - 1 - index_pos,
    }


def _line_from_points(points):
    x1, y1 = points[0]
    x2, y2 = points[-1]
    if x2 == x1:
        return None
    slope = (y2 - y1) / (x2 - x1)
    intercept = y1 - slope * x1
    return slope, intercept


def _line_value(line, x):
    slope, intercept = line
    return slope * x + intercept


def _line_payload(name, line, x1, x2, color):
    return {
        "name": name,
        "x1": int(x1),
        "y1": float(_line_value(line, x1)),
        "x2": int(x2),
        "y2": float(_line_value(line, x2)),
        "color": color,
    }


def _trade_levels_for_channel(df, index_pos, upper, lower, direction, x_start):
    entry = float(df["close"].iloc[index_pos])
    upper_now = float(_line_value(upper, index_pos))
    lower_now = float(_line_value(lower, index_pos))
    upper_start = float(_line_value(upper, x_start))
    lower_start = float(_line_value(lower, x_start))
    height = abs(upper_start - lower_start)
    buffer = max(height * 0.05, entry * 0.001)
    if direction == "bullish":
        stop = lower_now - buffer
        target = entry + height
    else:
        stop = upper_now + buffer
        target = entry - height
    risk = abs(entry - stop)
    reward = abs(target - entry)
    return {
        "entry_price": entry,
        "stop_price": stop,
        "target_price": target,
        "risk_reward": (reward / risk) if risk > 0 else None,
    }


def _pivot_points(df, end_idx, window=120, order=3):
    start = max(0, end_idx - window + 1)
    highs = []
    lows = []
    for i in range(start + order, end_idx - order + 1):
        high = df["high"].iloc[i]
        low = df["low"].iloc[i]
        high_win = df["high"].iloc[i - order : i + order + 1]
        low_win = df["low"].iloc[i - order : i + order + 1]
        if high == high_win.max():
            highs.append((i, high))
        if low == low_win.min():
            lows.append((i, low))
    return highs, lows


def _close_pivot_points(df, end_idx, window=160, order=3):
    end_idx = min(int(end_idx), len(df) - 1)
    start = max(0, end_idx - int(window) + 1)
    closes = df["close"]
    highs = []
    lows = []
    for i in range(start + order, end_idx - order + 1):
        val = closes.iloc[i]
        win = closes.iloc[i - order : i + order + 1]
        if pd.isna(val):
            continue
        if val == win.max():
            highs.append((i, float(val)))
        if val == win.min():
            lows.append((i, float(val)))
    return highs, lows


def _slope_flat_threshold(df, start_idx, end_idx):
    window = df["close"].iloc[max(0, start_idx):end_idx + 1]
    avg_price = float(window.mean()) if len(window) else float(df["close"].iloc[end_idx])
    return max(abs(avg_price) * 0.00008, 1e-12)


def _prior_trend_from_close(df, pattern_start, lookback=80, min_change=0.015):
    if pattern_start <= 5:
        return None
    start = max(0, int(pattern_start) - int(lookback))
    base = float(df["close"].iloc[start])
    now = float(df["close"].iloc[pattern_start])
    if base <= 0:
        return None
    change = (now / base) - 1
    if change >= min_change:
        return "up"
    if change <= -min_change:
        return "down"
    return None


def _line_near_flat(line, df, start_idx, end_idx, multiplier=1.0):
    slope, _ = line
    return abs(slope) <= _slope_flat_threshold(df, start_idx, end_idx) * multiplier


def _fit_line(points):
    if len(points) < 2:
        return None
    xs = [float(p[0]) for p in points]
    ys = [float(p[1]) for p in points]
    n = float(len(points))
    x_mean = sum(xs) / n
    y_mean = sum(ys) / n
    den = sum((x - x_mean) ** 2 for x in xs)
    if den <= 0:
        return None
    slope = sum((x - x_mean) * (y - y_mean) for x, y in zip(xs, ys)) / den
    intercept = y_mean - slope * x_mean
    return slope, intercept


def _close_pivots_in_range(df, start_idx, end_idx, order=2):
    closes = df["close"]
    start_idx = max(order, int(start_idx))
    end_idx = min(len(df) - 1 - order, int(end_idx))
    highs = []
    lows = []
    for i in range(start_idx, end_idx + 1):
        val = float(closes.iloc[i])
        win = closes.iloc[i - order : i + order + 1]
        if val == float(win.max()):
            highs.append((i, val))
        if val == float(win.min()):
            lows.append((i, val))
    return highs, lows


def _avg_price(points):
    if not points:
        return None
    return sum(float(p[1]) for p in points) / len(points)


def _range_band_score(df, start_idx, end_idx, upper, lower):
    closes = df["close"].iloc[start_idx:end_idx + 1]
    if closes.empty:
        return 0.0
    avg = float(closes.mean())
    tol = max(abs(avg) * 0.0025, 1e-12)
    inside = 0
    for idx, close in zip(range(start_idx, end_idx + 1), closes):
        u = _line_value(upper, idx)
        l = _line_value(lower, idx)
        if u < l:
            return 0.0
        if l - tol <= float(close) <= u + tol:
            inside += 1
    return inside / len(closes)


def _strict_close_inside_range(df, start_idx, end_idx, upper, lower):
    closes = df["close"].iloc[start_idx:end_idx + 1]
    if closes.empty:
        return False
    avg = float(closes.mean())
    # Tiny numerical buffer only; the rule remains that all 30m closes stay inside.
    tol = max(abs(avg) * 0.0002, 1e-12)
    for idx, close in zip(range(start_idx, end_idx + 1), closes):
        u = _line_value(upper, idx)
        l = _line_value(lower, idx)
        if u <= l:
            return False
        val = float(close)
        if val > u + tol or val < l - tol:
            return False
    return True


def _close_envelope_lines(df, start_idx, end_idx, upper, lower):
    closes = df["close"].iloc[start_idx:end_idx + 1]
    if closes.empty:
        return None, None
    avg = float(closes.mean())
    eps = max(abs(avg) * 0.00015, 1e-12)
    max_above_upper = max(
        float(close) - _line_value(upper, idx)
        for idx, close in zip(range(start_idx, end_idx + 1), closes)
    )
    min_below_lower = min(
        float(close) - _line_value(lower, idx)
        for idx, close in zip(range(start_idx, end_idx + 1), closes)
    )
    upper_shift = max(0.0, max_above_upper) + eps
    lower_shift = min(0.0, min_below_lower) - eps
    upper_env = (upper[0], upper[1] + upper_shift)
    lower_env = (lower[0], lower[1] + lower_shift)
    if not _strict_close_inside_range(df, start_idx, end_idx, upper_env, lower_env):
        return None, None
    return upper_env, lower_env


def _line_touch_count(points, line, avg_price, tolerance_pct=0.006):
    if not points:
        return 0
    tol = max(abs(avg_price) * tolerance_pct, 1e-12)
    return sum(1 for idx, price in points if abs(float(price) - _line_value(line, int(idx))) <= tol)


def _breakout_side_for_lines(df, index_pos, upper, lower):
    close_now = float(df["close"].iloc[index_pos])
    close_prev = float(df["close"].iloc[index_pos - 1])
    upper_now = _line_value(upper, index_pos)
    lower_now = _line_value(lower, index_pos)
    upper_prev = _line_value(upper, index_pos - 1)
    lower_prev = _line_value(lower, index_pos - 1)
    avg = float(df["close"].iloc[max(0, index_pos - 20):index_pos + 1].mean())
    tol = max(abs(avg) * 0.0005, 1e-12)
    if close_now > upper_now + tol and close_prev <= upper_prev + tol:
        return "upper"
    if close_now < lower_now - tol and close_prev >= lower_prev - tol:
        return "lower"
    return None


def _continuation_levels(df, index_pos, upper, lower, direction, x_start):
    upper_start = float(_line_value(upper, x_start))
    lower_start = float(_line_value(lower, x_start))
    upper_now = float(_line_value(upper, index_pos))
    lower_now = float(_line_value(lower, index_pos))
    height = abs(upper_start - lower_start)
    last_close = float(df["close"].iloc[index_pos])
    entry = upper_now if direction == "bullish" else lower_now
    buffer = max(height * 0.08, last_close * 0.002)
    if direction == "bullish":
        stop = lower_now - buffer
        target = entry + height
    else:
        stop = upper_now + buffer
        target = entry - height
    risk = abs(entry - stop)
    reward = abs(target - entry)
    return {
        "entry_price": entry,
        "stop_price": stop,
        "target_price": target,
        "risk_reward": (reward / risk) if risk > 0 else None,
    }


def _continuation_event(df, index_pos, pattern, direction, upper, lower, x_start, high_pts, low_pts, breakout_side):
    row = df.iloc[index_pos]
    info = analyze_candle(row["open"], row["high"], row["low"], row["close"])
    levels = _continuation_levels(df, index_pos, upper, lower, direction, x_start)
    upper_now = float(_line_value(upper, index_pos))
    lower_now = float(_line_value(lower, index_pos))
    width = abs(upper_now - lower_now)
    entry = float(row["close"])
    move_pct = (abs(entry - levels["target_price"]) / entry * 100) if entry else 0.0
    points = []
    for name, pts in [("H", high_pts), ("L", low_pts)]:
        for n, p in enumerate(pts[-3:], 1):
            points.append({
                "label": f"{name}{n}",
                "index": int(p[0]),
                "time": df.index[int(p[0])],
                "price": float(p[1]),
                "kind": "close",
            })
    return {
        "time": df.index[index_pos],
        "open": row["open"],
        "high": row["high"],
        "low": row["low"],
        "close": row["close"],
        "type": direction,
        "ratio": round((width / entry * 100) if entry else 0.0, 3),
        "strength_percent": info["strength_percent"],
        "crossed": ["close_pivots"],
        "pattern": pattern,
        "breakout_side": breakout_side,
        "pattern_lines": [
            _line_payload("close resistance", upper, x_start, index_pos, "#ff3b30"),
            _line_payload("close support", lower, x_start, index_pos, "#4fa3ff"),
        ],
        "pivots": points,
        "move_pct": move_pct,
        "reversal_time": None,
        "age_bars": len(df) - 1 - index_pos,
        **levels,
    }


def _continuation_pattern_event_at(df, index_pos):
    if index_pos < 45:
        return None

    best = None
    best_score = 0.0
    for length in [18, 24, 30, 38, 48, 60, 76, 96, 120]:
        end_idx = index_pos - 1
        x_start = end_idx - length + 1
        if x_start < 8:
            continue

        high_pts, low_pts = _close_pivots_in_range(df, x_start, end_idx, order=2)
        if len(high_pts) < 2 or len(low_pts) < 2:
            continue

        avg = float(df["close"].iloc[x_start:end_idx + 1].mean())
        trend = _prior_trend_from_close(df, x_start)
        upper_fit = _fit_line(high_pts)
        lower_fit = _fit_line(low_pts)
        if upper_fit is None or lower_fit is None:
            continue

        candidates = []
        upper_rect_price = _avg_price(high_pts)
        lower_rect_price = _avg_price(low_pts)
        if upper_rect_price is not None and lower_rect_price is not None and upper_rect_price > lower_rect_price:
            candidates.append(("rectangle", (0.0, upper_rect_price), (0.0, lower_rect_price)))
        candidates.append(("sloped", upper_fit, lower_fit))

        for family, upper, lower in candidates:
            width_start = _line_value(upper, x_start) - _line_value(lower, x_start)
            width_end = _line_value(upper, end_idx) - _line_value(lower, end_idx)
            width_now = _line_value(upper, index_pos) - _line_value(lower, index_pos)
            if width_start <= 0 or width_end <= 0 or width_now <= 0:
                continue

            band_score = _range_band_score(df, x_start, end_idx, upper, lower)
            if band_score < 0.72:
                continue

            side = _breakout_side_for_lines(df, index_pos, upper, lower)
            if side is None:
                continue

            upper_slope, _ = upper
            lower_slope, _ = lower
            flat_upper = _line_near_flat(upper, df, x_start, index_pos, multiplier=1.5)
            flat_lower = _line_near_flat(lower, df, x_start, index_pos, multiplier=1.5)
            converging = width_end <= width_start * 0.86
            nearly_parallel = abs(width_end - width_start) / width_start <= 0.28
            pattern = None
            direction = None

            if family == "rectangle" and flat_upper and flat_lower:
                if side == "upper" and trend == "up":
                    pattern, direction = "bullish_rectangle", "bullish"
                elif side == "lower" and trend == "down":
                    pattern, direction = "bearish_rectangle", "bearish"
            elif flat_upper and lower_slope > 0 and side == "upper":
                pattern, direction = "ascending_triangle", "bullish"
            elif flat_lower and upper_slope < 0 and side == "lower":
                pattern, direction = "descending_triangle", "bearish"
            elif converging and upper_slope < 0 and lower_slope > 0:
                if trend == "up" and side == "upper":
                    pattern, direction = "bullish_pennant", "bullish"
                elif trend == "down" and side == "lower":
                    pattern, direction = "bearish_pennant", "bearish"
                elif side == "upper":
                    pattern, direction = "symmetrical_triangle", "bullish"
                elif side == "lower":
                    pattern, direction = "symmetrical_triangle", "bearish"
            elif converging and trend == "up" and upper_slope < 0 and lower_slope < 0 and upper_slope < lower_slope and side == "upper":
                pattern, direction = "falling_wedge", "bullish"
            elif converging and trend == "down" and upper_slope > 0 and lower_slope > 0 and upper_slope < lower_slope and side == "lower":
                pattern, direction = "rising_wedge", "bearish"
            elif nearly_parallel and trend == "up" and upper_slope < 0 and lower_slope < 0 and side == "upper":
                pattern, direction = "bullish_flag", "bullish"
            elif nearly_parallel and trend == "down" and upper_slope > 0 and lower_slope > 0 and side == "lower":
                pattern, direction = "bearish_flag", "bearish"

            if pattern is None:
                continue

            touches = (
                _line_touch_count(high_pts, upper, avg)
                + _line_touch_count(low_pts, lower, avg)
            )
            close_now = float(df["close"].iloc[index_pos])
            breakout_line = _line_value(upper if side == "upper" else lower, index_pos)
            breakout_pct = abs(close_now - breakout_line) / close_now if close_now else 0.0
            score = band_score * 55 + min(touches, 6) * 6 + min(length, 80) * 0.12 + min(breakout_pct * 1000, 10)
            event = _continuation_event(
                df,
                index_pos,
                pattern,
                direction,
                upper,
                lower,
                x_start,
                high_pts,
                low_pts,
                side,
            )
            event["pattern_window"] = length
            event["line_fit_score"] = round(score, 2)
            if score > best_score:
                best = event
                best_score = score

    return best


def detect_continuation_patterns(df, lookback_bars=6):
    # Robust v2 scanner: boundaries come from real candle swing highs/lows and
    # alerts are emitted before the break (PRE-BREAKOUT) as well as on BREAKOUT.
    from pattern_scanner import detect_patterns
    return detect_patterns(df, lookback_bars=lookback_bars)


def _triangle_or_wedge_break_event_at(df, index_pos, lines):
    if index_pos < 30:
        return None
    highs, lows = _pivot_points(df, index_pos, window=140, order=3)
    if len(highs) < 3 or len(lows) < 3:
        return None

    high_pts = highs[-3:]
    low_pts = lows[-3:]
    upper = _line_from_points(high_pts)
    lower = _line_from_points(low_pts)
    if upper is None or lower is None:
        return None

    upper_slope, _ = upper
    lower_slope, _ = lower
    avg_price = df["close"].iloc[max(0, index_pos - 80) : index_pos + 1].mean()
    flat = max(avg_price * 0.00008, 1e-12)

    x_start = min(high_pts[0][0], low_pts[0][0])
    width_start = _line_value(upper, x_start) - _line_value(lower, x_start)
    width_now = _line_value(upper, index_pos) - _line_value(lower, index_pos)
    if width_start <= 0 or width_now <= 0 or width_now > width_start * 0.95:
        return None

    pattern = None
    if abs(upper_slope) <= flat and lower_slope > flat:
        pattern = "ascending_triangle"
    elif upper_slope < -flat and abs(lower_slope) <= flat:
        pattern = "descending_triangle"
    elif upper_slope < -flat and lower_slope > flat:
        pattern = "symmetrical_triangle"
    elif upper_slope > flat and lower_slope > flat and lower_slope > upper_slope:
        pattern = "rising_wedge"
    elif upper_slope < -flat and lower_slope < -flat and lower_slope > upper_slope:
        pattern = "falling_wedge"
    if pattern is None:
        return None

    close_now = df["close"].iloc[index_pos]
    close_prev = df["close"].iloc[index_pos - 1]
    upper_now = _line_value(upper, index_pos)
    lower_now = _line_value(lower, index_pos)
    upper_prev = _line_value(upper, index_pos - 1)
    lower_prev = _line_value(lower, index_pos - 1)

    if close_now > upper_now and close_prev <= upper_prev:
        direction = "bullish"
        side = "upper"
    elif close_now < lower_now and close_prev >= lower_prev:
        direction = "bearish"
        side = "lower"
    else:
        return None

    row = df.iloc[index_pos]
    info = analyze_candle(row["open"], row["high"], row["low"], row["close"])
    levels = _trade_levels_for_channel(df, index_pos, upper, lower, direction, x_start)
    x2 = index_pos
    return {
        "time": df.index[index_pos],
        "open": row["open"],
        "high": row["high"],
        "low": row["low"],
        "close": row["close"],
        "type": direction,
        "ratio": info["ratio"],
        "strength_percent": info["strength_percent"],
        "crossed": [pattern],
        "pattern": pattern,
        "breakout_side": side,
        "pattern_lines": [
            _line_payload("upper", upper, x_start, x2, "#4fa3ff"),
            _line_payload("lower", lower, x_start, x2, "#ffb74d"),
        ],
        **levels,
        "move_pct": 0.0,
        "reversal_time": None,
        "age_bars": len(df) - 1 - index_pos,
    }


def _touches_line(points, df, line_col="dema_264", tolerance_pct=0.003):
    matches = []
    for idx, price in points:
        line_val = df[line_col].iloc[idx]
        if pd.isna(line_val) or line_val == 0:
            continue
        if abs(price - line_val) / abs(line_val) <= tolerance_pct:
            matches.append((idx, price))
    return matches


def _black_line_pattern_break_event_at(df, index_pos, lines):
    if index_pos < 30:
        return None
    highs, lows = _pivot_points(df, index_pos, window=150, order=3)
    if len(highs) < 2 or len(lows) < 2:
        return None

    close_now = df["close"].iloc[index_pos]
    close_prev = df["close"].iloc[index_pos - 1]

    support_lows = _touches_line(lows[-5:], df, "dema_264", tolerance_pct=0.004)
    if len(support_lows) >= 2 and len(highs) >= 2:
        high_pts = highs[-3:] if len(highs) >= 3 else highs[-2:]
        upper = _line_from_points(high_pts)
        support_pts = support_lows[-2:]
        lower = _line_from_points(
            [
                (support_pts[0][0], df["dema_264"].iloc[support_pts[0][0]]),
                (index_pos, df["dema_264"].iloc[index_pos]),
            ]
        )
        if upper is not None and lower is not None:
            upper_slope, _ = upper
            upper_now = _line_value(upper, index_pos)
            upper_prev = _line_value(upper, index_pos - 1)
            support_now = df["dema_264"].iloc[index_pos]
            if (
                upper_slope < 0
                and close_now > upper_now
                and close_prev <= upper_prev
                and close_now > support_now
            ):
                x_start = min(high_pts[0][0], support_pts[0][0])
                levels = _trade_levels_for_channel(df, index_pos, upper, lower, "bullish", x_start)
                row = df.iloc[index_pos]
                info = analyze_candle(row["open"], row["high"], row["low"], row["close"])
                return {
                    "time": df.index[index_pos],
                    "open": row["open"],
                    "high": row["high"],
                    "low": row["low"],
                    "close": row["close"],
                    "type": "bullish",
                    "ratio": info["ratio"],
                    "strength_percent": info["strength_percent"],
                    "crossed": ["black_support_pattern"],
                    "pattern": "black_support_triangle",
                    "breakout_side": "upper",
                    "pattern_lines": [
                        _line_payload("resistance", upper, x_start, index_pos, "#4fa3ff"),
                        _line_payload("black_support", lower, x_start, index_pos, "#8e8e8e"),
                    ],
                    **levels,
                    "move_pct": 0.0,
                    "reversal_time": None,
                    "age_bars": len(df) - 1 - index_pos,
                }

    resistance_highs = _touches_line(highs[-5:], df, "dema_264", tolerance_pct=0.004)
    if len(resistance_highs) >= 2 and len(lows) >= 2:
        low_pts = lows[-3:] if len(lows) >= 3 else lows[-2:]
        lower = _line_from_points(low_pts)
        resist_pts = resistance_highs[-2:]
        upper = _line_from_points(
            [
                (resist_pts[0][0], df["dema_264"].iloc[resist_pts[0][0]]),
                (index_pos, df["dema_264"].iloc[index_pos]),
            ]
        )
        if upper is not None and lower is not None:
            lower_slope, _ = lower
            lower_now = _line_value(lower, index_pos)
            lower_prev = _line_value(lower, index_pos - 1)
            resistance_now = df["dema_264"].iloc[index_pos]
            if (
                lower_slope > 0
                and close_now < lower_now
                and close_prev >= lower_prev
                and close_now < resistance_now
            ):
                x_start = min(low_pts[0][0], resist_pts[0][0])
                levels = _trade_levels_for_channel(df, index_pos, upper, lower, "bearish", x_start)
                row = df.iloc[index_pos]
                info = analyze_candle(row["open"], row["high"], row["low"], row["close"])
                return {
                    "time": df.index[index_pos],
                    "open": row["open"],
                    "high": row["high"],
                    "low": row["low"],
                    "close": row["close"],
                    "type": "bearish",
                    "ratio": info["ratio"],
                    "strength_percent": info["strength_percent"],
                    "crossed": ["black_resistance_pattern"],
                    "pattern": "black_resistance_triangle",
                    "breakout_side": "lower",
                    "pattern_lines": [
                        _line_payload("black_resistance", upper, x_start, index_pos, "#8e8e8e"),
                        _line_payload("support", lower, x_start, index_pos, "#ffb74d"),
                    ],
                    **levels,
                    "move_pct": 0.0,
                    "reversal_time": None,
                    "age_bars": len(df) - 1 - index_pos,
                }

    return None


def _scan_event_at(df, index_pos, lines, scan_mode):
    if scan_mode == "purple_cross_all":
        return _purple_cross_all_event_at(df, index_pos, lines)
    if scan_mode == "purple_full_body_break":
        return _purple_full_body_break_event_at(df, index_pos, lines)
    if scan_mode == "black_cross_white":
        return _black_cross_white_event_at(df, index_pos, lines)
    if scan_mode == "white_full_body_clustered":
        return _white_full_body_break_clustered_event_at(df, index_pos, lines)
    if scan_mode == "purple_full_body_then_yellow_cross":
        return _purple_full_body_then_yellow_cross_event_at(df, index_pos, lines)
    if scan_mode == "triangle_wedge_break":
        return _triangle_or_wedge_break_event_at(df, index_pos, lines)
    if scan_mode == "black_line_pattern_break":
        return _black_line_pattern_break_event_at(df, index_pos, lines)
    return _three_line_event_at(df, index_pos, lines)


def find_three_line_full_body(
    symbol,
    limit=100,
    days=10,
    max_days=180,
    verbose=False,
    stop_cb=None,
):
    resolved = resolve_symbol(symbol) or symbol
    results = []
    df = pd.DataFrame()
    while days <= max_days and len(results) < limit:
        if stop_cb and stop_cb():
            break
        df = fetch_last_days_tf(resolved, days=days, timeframe="5m", extra_days=2, verbose=verbose)
        if df.empty:
            break
        df = compute_indicators(df)

        results = []
        lines = _three_line_series(df)
        for i in range(len(df)):
            if stop_cb and stop_cb():
                break
            event = _three_line_event_at(df, i, lines)
            if event:
                event["symbol"] = resolved
                event["timeframe"] = "5m"
                results.append(event)
        if len(results) < limit:
            days *= 2

    results = results[-limit:]
    return results, df



# v8 Japanese candlestick confirmation filter.
# Pattern set follows the user-supplied Japanese-candlestick reference PDF:
# single, double and triple candle formations.

def detect_japanese_candles(df, end_pos=None, recent_bars=24):
    """Detect the Japanese candlestick formations listed in japanes candle(1).pdf.

    V20.9 deliberately follows the supplied reference more strictly:
    - reversal names require the trend context shown in the PDF examples;
    - engulfing compares real bodies and rejects flat-context lookalikes;
    - multi-candle patterns use ordering/containment rules, not just colour;
    - results carry exact source-row metadata used by the GUI reference panel.
    """
    if df is None or len(df) < 4:
        return []
    end = len(df) - 1 if end_pos is None else min(int(end_pos), len(df) - 1)
    start = max(0, end - max(6, int(recent_bars)) + 1)
    hits = []

    def vals(i):
        r = df.iloc[i]
        o, h, l, c = map(float, (r["open"], r["high"], r["low"], r["close"]))
        rng = max(h - l, 1e-12)
        body = abs(c - o)
        upper = h - max(o, c)
        lower = min(o, c) - l
        return o, h, l, c, rng, body, upper, lower

    def trend_context(before_i, bars=10):
        """Return (up/down/flat, strength) using displacement + slope / average range."""
        a = max(0, int(before_i) - int(bars))
        b = int(before_i)
        if b - a < 4:
            return "flat", 0.0
        closes = df["close"].iloc[a:b].astype(float).to_numpy()
        highs = df["high"].iloc[a:b].astype(float).to_numpy()
        lows = df["low"].iloc[a:b].astype(float).to_numpy()
        avg_range = max(float(np.mean(np.maximum(highs - lows, 1e-12))), 1e-12)
        x = np.arange(len(closes), dtype=float)
        slope = float(np.polyfit(x, closes, 1)[0]) * max(len(closes) - 1, 1)
        displacement = float(closes[-1] - closes[0])
        score = (0.55 * displacement + 0.45 * slope) / avg_range
        if score >= 1.15:
            return "up", min(abs(score) / 4.0, 1.0)
        if score <= -1.15:
            return "down", min(abs(score) / 4.0, 1.0)
        return "flat", min(abs(score) / 4.0, 1.0)

    def body_bounds(o, c):
        return min(o, c), max(o, c)

    def add(name, direction, i0, i1=None, quality=1.0, context="", context_strength=0.0):
        i1 = i0 if i1 is None else i1
        hits.append({
            "name": name,
            "direction": direction,
            "time": df.index[i1],
            "start_time": df.index[i0],
            "bars": i1 - i0 + 1,
            "start_index": int(i0),
            "end_index": int(i1),
            "quality": float(max(0.0, min(1.0, quality))),
            "context": context,
            "context_strength": float(context_strength),
        })

    for i in range(start, end + 1):
        o, h, l, c, r, b, u, w = vals(i)
        bullish = c > o
        bearish = c < o
        body_ratio = b / r
        ctx, ctx_strength = trend_context(i)

        # --- Single candle patterns from the supplied PDF ---
        if body_ratio <= 0.06 and u / r >= 0.16 and w / r >= 0.16:
            add("Doji", "neutral", i, quality=0.80, context=ctx, context_strength=ctx_strength)
        elif body_ratio <= 0.25 and u / r >= 0.22 and w / r >= 0.22:
            add("Spinning Top", "neutral", i, quality=0.68, context=ctx, context_strength=ctx_strength)

        if bullish and body_ratio >= 0.88 and u / r <= 0.06 and w / r <= 0.06:
            add("White Marubozu", "bullish", i, quality=0.88, context=ctx, context_strength=ctx_strength)
        if bearish and body_ratio >= 0.88 and u / r <= 0.06 and w / r <= 0.06:
            add("Black Marubozu", "bearish", i, quality=0.88, context=ctx, context_strength=ctx_strength)

        hammer_shape = body_ratio <= 0.38 and w >= 2.0 * max(b, 1e-12) and u <= max(b * 0.55, r * 0.09)
        inverted_shape = body_ratio <= 0.38 and u >= 2.0 * max(b, 1e-12) and w <= max(b * 0.55, r * 0.09)
        if hammer_shape and ctx == "down":
            add("Hammer", "bullish", i, quality=0.88 + 0.08 * ctx_strength, context=ctx, context_strength=ctx_strength)
        if hammer_shape and ctx == "up":
            add("Hanging Man", "bearish", i, quality=0.82 + 0.08 * ctx_strength, context=ctx, context_strength=ctx_strength)
        if inverted_shape and ctx == "down":
            add("Inverted Hammer", "bullish", i, quality=0.84 + 0.08 * ctx_strength, context=ctx, context_strength=ctx_strength)
        if inverted_shape and ctx == "up":
            add("Shooting Star", "bearish", i, quality=0.88 + 0.08 * ctx_strength, context=ctx, context_strength=ctx_strength)

        if i >= 1:
            po, ph, pl, pc, pr, pb, pu, pw = vals(i - 1)
            pctx, pctx_strength = trend_context(i - 1)
            prev_bull = pc > po
            prev_bear = pc < po
            p_lo, p_hi = body_bounds(po, pc)
            c_lo, c_hi = body_bounds(o, c)
            # Engulfing: the second REAL BODY fully covers the first and context must agree
            # with the reversal shown in the PDF reference.
            engulf_margin = max((p_hi - p_lo) * 0.02, 1e-12)
            if pctx == "down" and prev_bear and bullish and c_lo <= p_lo + engulf_margin and c_hi >= p_hi - engulf_margin and b >= pb * 0.90:
                add("Bullish Engulfing", "bullish", i - 1, i, 0.94 + 0.04 * pctx_strength, pctx, pctx_strength)
            if pctx == "up" and prev_bull and bearish and c_lo <= p_lo + engulf_margin and c_hi >= p_hi - engulf_margin and b >= pb * 0.90:
                add("Bearish Engulfing", "bearish", i - 1, i, 0.94 + 0.04 * pctx_strength, pctx, pctx_strength)

            tol = max(r, pr) * 0.08
            if pctx == "up" and abs(h - ph) <= tol and bearish:
                add("Tweezer Tops", "bearish", i - 1, i, 0.80 + 0.08 * pctx_strength, pctx, pctx_strength)
            if pctx == "down" and abs(l - pl) <= tol and bullish:
                add("Tweezer Bottoms", "bullish", i - 1, i, 0.80 + 0.08 * pctx_strength, pctx, pctx_strength)

        if i >= 2:
            ao, ah, al, ac, ar, ab, au, aw = vals(i - 2)
            mo, mh, ml, mc, mr, mb, mu, mw = vals(i - 1)
            ctx3, ctx3_strength = trend_context(i - 2)
            a_bull, a_bear = ac > ao, ac < ao
            m_bull, m_bear = mc > mo, mc < mo

            # Morning / Evening Star. Gaps are not mandatory in 24/7 markets,
            # but the small middle body and midpoint penetration are mandatory.
            if ctx3 == "down" and a_bear and ab / ar >= 0.48 and mb / mr <= 0.32 and bullish and c >= (ao + ac) / 2.0:
                add("Morning Star", "bullish", i - 2, i, 0.94 + 0.04 * ctx3_strength, ctx3, ctx3_strength)
            if ctx3 == "up" and a_bull and ab / ar >= 0.48 and mb / mr <= 0.32 and bearish and c <= (ao + ac) / 2.0:
                add("Evening Star", "bearish", i - 2, i, 0.94 + 0.04 * ctx3_strength, ctx3, ctx3_strength)

            # Three White Soldiers / Three Black Crows: sequential bodies and closes.
            if ctx3 == "down" and a_bull and m_bull and bullish:
                a_lo, a_hi = body_bounds(ao, ac); m_lo, m_hi = body_bounds(mo, mc)
                soldiers = (ac < mc < c and a_lo <= mo <= a_hi and m_lo <= o <= m_hi and
                            ab / ar >= 0.42 and mb / mr >= 0.42 and b / r >= 0.42 and
                            au / ar <= 0.35 and mu / mr <= 0.35 and u / r <= 0.35)
                if soldiers:
                    add("Three White Soldiers", "bullish", i - 2, i, 0.93 + 0.04 * ctx3_strength, ctx3, ctx3_strength)

            if ctx3 == "up" and a_bear and m_bear and bearish:
                a_lo, a_hi = body_bounds(ao, ac); m_lo, m_hi = body_bounds(mo, mc)
                crows = (ac > mc > c and a_lo <= mo <= a_hi and m_lo <= o <= m_hi and
                         ab / ar >= 0.42 and mb / mr >= 0.42 and b / r >= 0.42 and
                         aw / ar <= 0.35 and mw / mr <= 0.35 and w / r <= 0.35)
                if crows:
                    add("Three Black Crows", "bearish", i - 2, i, 0.93 + 0.04 * ctx3_strength, ctx3, ctx3_strength)

            # Three Inside Up / Down: the second REAL BODY is inside the first;
            # the third candle confirms beyond the first body's edge.
            a_lo, a_hi = body_bounds(ao, ac)
            m_lo, m_hi = body_bounds(mo, mc)
            if ctx3 == "down" and a_bear and m_bull and a_lo <= m_lo and m_hi <= a_hi and bullish and c > a_hi:
                add("Three Inside Up", "bullish", i - 2, i, 0.91 + 0.04 * ctx3_strength, ctx3, ctx3_strength)
            if ctx3 == "up" and a_bull and m_bear and a_lo <= m_lo and m_hi <= a_hi and bearish and c < a_lo:
                add("Three Inside Down", "bearish", i - 2, i, 0.91 + 0.04 * ctx3_strength, ctx3, ctx3_strength)

    # De-duplicate identical pattern/end-bar combinations.
    out, seen = [], set()
    for hit in hits:
        key = (hit["name"], int(hit["end_index"]))
        if key not in seen:
            seen.add(key)
            out.append(hit)
    return out


def _japanese_confirmation_for_event(df, event, recent_bars=36):
    """Choose the freshest, directionally relevant Japanese formation for one PRE setup.

    V20.9 fixes the old failure where a visually plausible but *flat-context* engulfing
    could outrank a newer textbook formation.  The selected pattern must be recent,
    preferably inside the active structure, and must agree with the continuation side
    unless it is a neutral Doji/Spinning Top.
    """
    if df is None or len(df) < 4:
        return None
    if str(event.get("pattern_state", "")).upper() != "PRE-BREAKOUT":
        return None

    event_pos = len(df) - 1
    et = event.get("time")
    if et is not None:
        try:
            event_pos = int(df.index.get_indexer([pd.Timestamp(et)], method="nearest")[0])
        except Exception:
            event_pos = len(df) - 1
    event_pos = max(0, min(event_pos, len(df) - 1))

    window = max(18, min(int(recent_bars or 36), 48))
    hits = detect_japanese_candles(df, end_pos=event_pos, recent_bars=window)
    if not hits:
        return None

    starts = []
    for line in (event.get("pattern_lines") or []):
        try:
            starts.append(int(line.get("x1")))
        except Exception:
            pass
    structure_start = max(0, min(starts)) if starts else max(0, event_pos - window + 1)

    expected = str(event.get("type", "")).lower()
    ranked = []
    for hit in hits:
        he = int(hit.get("end_index", event_pos))
        hs = int(hit.get("start_index", he))
        if he > event_pos:
            continue
        lag = max(0, event_pos - he)
        # "Latest pattern" policy: do not reach far back just to satisfy the checkbox.
        if lag > 24:
            continue
        direction = str(hit.get("direction", "neutral")).lower()
        if direction not in {expected, "neutral"}:
            continue
        inside = hs >= structure_start
        quality = float(hit.get("quality", 0.5))
        context_strength = float(hit.get("context_strength", 0.0))
        # Recency dominates; shape/context decide ties. A fresh textbook hit wins.
        score = (
            quality * 100.0
            + context_strength * 12.0
            + (18.0 if inside else 0.0)
            + (14.0 if direction == expected else 2.0)
            - lag * 3.2
        )
        x = dict(hit)
        x["confirmation_score"] = round(score, 2)
        x["bars_before_signal"] = lag
        x["inside_active_structure"] = inside
        x["structure_start_index"] = structure_start
        exact = []
        for pos in range(max(0, hs), min(event_pos, he) + 1):
            rr = df.iloc[pos]
            exact.append({
                "time": df.index[pos],
                "open": float(rr["open"]),
                "high": float(rr["high"]),
                "low": float(rr["low"]),
                "close": float(rr["close"]),
            })
        x["ohlc"] = exact
        ranked.append(x)

    if not ranked:
        return None
    ranked.sort(key=lambda z: (int(z["end_index"]), float(z["confirmation_score"])), reverse=True)
    # Latest valid formation first; score only breaks ties on the same end bar.
    latest_end = int(ranked[0]["end_index"])
    same_latest = [z for z in ranked if int(z["end_index"]) == latest_end]
    return max(same_latest, key=lambda z: float(z["confirmation_score"]))

def latest_closed_bar_position(df, timeframe="30m"):
    """Return the position of the newest fully closed OHLCV bar.

    MEXC normally includes the currently-forming candle, but some endpoints/cache
    paths can return only closed bars.  This time-aware check avoids both a one-bar
    delay and accidental use of an unfinished candle.
    """
    if df is None or len(df) < 1:
        return None
    minutes = {"1m":1,"5m":5,"15m":15,"30m":30,"1h":60,"4h":240,"1d":1440}.get(str(timeframe),30)
    last_ts = pd.Timestamp(df.index[-1])
    now = pd.Timestamp.now(tz=last_ts.tz) if last_ts.tzinfo is not None else pd.Timestamp.utcnow().tz_localize(None)
    if last_ts + pd.Timedelta(minutes=minutes) <= now:
        return len(df)-1
    return len(df)-2 if len(df) >= 2 else None


def check_continuation_watch_breakout(base_df, live_df, event):
    """Return a breakout only when the newest CLOSED candle is outside a watched line."""
    if base_df is None or live_df is None or len(base_df) < 3 or len(live_df) < 3:
        return None
    timeframe = str(event.get("timeframe") or "30m")
    live_df = _drop_future_live_bars(live_df, timeframe=timeframe, allowance_bars=1)
    base_df = _drop_future_live_bars(base_df, timeframe=timeframe, allowance_bars=1)
    if live_df is None or base_df is None or len(live_df) < 3 or len(base_df) < 3:
        return None
    if str(event.get("pattern_state","")).upper() != "PRE-BREAKOUT":
        return None
    lines = event.get("pattern_lines") or []
    if len(lines) < 2:
        return None

    closed_pos = latest_closed_bar_position(live_df, event.get("timeframe","30m"))
    if closed_pos is None or closed_pos < 0:
        return None
    row = live_df.iloc[closed_pos]
    closed_time = pd.Timestamp(live_df.index[closed_pos])
    signal_time = pd.Timestamp(event.get("time"))
    try:
        if closed_time.tzinfo is not None and signal_time.tzinfo is None:
            signal_time = signal_time.tz_localize(closed_time.tzinfo)
        elif closed_time.tzinfo is None and signal_time.tzinfo is not None:
            signal_time = signal_time.tz_localize(None)
    except Exception:
        pass
    if closed_time <= signal_time:
        return None

    idx = pd.to_datetime(base_df.index)
    diffs = pd.Series(idx[1:] - idx[:-1])
    positive = diffs[diffs > pd.Timedelta(0)]
    step = positive.median() if len(positive) else pd.Timedelta(0)
    if not isinstance(step, pd.Timedelta) or step <= pd.Timedelta(0):
        return None

    def line_at(line, ts):
        x1, x2 = int(line.get("x1",0)), int(line.get("x2",0))
        if x1 < 0 or x2 < 0 or x1 >= len(base_df) or x2 >= len(base_df) or x2 == x1:
            return None
        y1, y2 = float(line["y1"]), float(line["y2"])
        slope = (y2-y1)/(x2-x1)
        t2 = pd.Timestamp(base_df.index[x2])
        t = pd.Timestamp(ts)
        try:
            if t.tzinfo is not None and t2.tzinfo is None: t2=t2.tz_localize(t.tzinfo)
            elif t.tzinfo is None and t2.tzinfo is not None: t=t.tz_localize(t2.tzinfo)
        except Exception:
            pass
        bars = float((t-t2)/step)
        return y2 + slope*bars

    upper = next((ln for ln in lines if "resist" in str(ln.get("name","")).lower()), lines[0])
    lower = next((ln for ln in lines if "support" in str(ln.get("name","")).lower()), lines[-1])
    upper_now, lower_now = line_at(upper, closed_time), line_at(lower, closed_time)
    if upper_now is None or lower_now is None:
        return None
    close = float(row["close"])
    if close > upper_now:
        side, direction, boundary = "upper", "bullish", upper_now
    elif close < lower_now:
        side, direction, boundary = "lower", "bearish", lower_now
    else:
        return None

    combined = pd.concat([base_df, live_df]).sort_index()
    combined = combined[~combined.index.duplicated(keep="last")]
    try:
        target_pos = int(combined.index.get_indexer([closed_time], method="nearest")[0])
    except Exception:
        target_pos = len(combined)-2

    out = dict(event)
    out.update({
        "time": combined.index[target_pos], "open": float(row["open"]), "high": float(row["high"]),
        "low": float(row["low"]), "close": close, "type": direction,
        "pattern_state": "BREAKOUT WATCH", "breakout_side": side, "age_bars": 0,
        "distance_to_breakout_pct": round(abs(close-boundary)/max(abs(close),1e-12)*100, 4),
        "watch_confirmed": True,
    })

    remapped=[]
    for ln in lines:
        old_x1=int(ln.get("x1",0)); old_x2=int(ln.get("x2",0))
        old_x1=max(0,min(old_x1,len(base_df)-1)); old_x2=max(0,min(old_x2,len(base_df)-1))
        t1=pd.Timestamp(base_df.index[old_x1])
        try: new_x1=int(combined.index.get_indexer([t1],method="nearest")[0])
        except Exception: new_x1=0
        y_target=line_at(ln,closed_time)
        remapped.append(dict(ln,x1=new_x1,x2=target_pos,y2=float(y_target)))
    out["pattern_lines"]=remapped

    new_pivots=[]
    for pv in event.get("pivots",[]) or []:
        cp=dict(pv); t=pv.get("time")
        if t is not None:
            try: cp["index"]=int(combined.index.get_indexer([pd.Timestamp(t)],method="nearest")[0])
            except Exception: pass
        new_pivots.append(cp)
    out["pivots"]=new_pivots
    return out, combined


def _drop_future_live_bars(df, timeframe="30m", allowance_bars=1):
    """Remove impossible future OHLC rows from live scans.

    Some synthetic/commodity feeds can occasionally return timestamps far beyond
    the workstation's current time. Those rows must never become actionable patterns.
    """
    if df is None or getattr(df, "empty", True):
        return df
    minutes = _timeframe_minutes(timeframe)
    idx = pd.to_datetime(df.index)
    now = pd.Timestamp.now(tz=idx.tz) if getattr(idx, "tz", None) is not None else pd.Timestamp.now()
    cutoff = now + pd.Timedelta(minutes=minutes * max(1, int(allowance_bars)))
    mask = idx <= cutoff
    if bool(np.all(mask)):
        return df
    clean = df.loc[mask].copy()
    return clean if not clean.empty else df.iloc[:0].copy()


# ---------------------------------------------------------------------------
# Kijun/Tenkan horizontal-parallel scanner ("ک - کیجون تنکان موازی")
# ---------------------------------------------------------------------------
KT_PARALLEL_MODE = "kijun_tenkan_parallel"
KT_MAX_CLOUD_CANDLES = 5      # distance limit to Span A / Span B (0..5 candles)
KT_AVG_RANGE_BARS = 20        # bars used to measure "one candle" for the price model


def _kt_ichimoku_frame(df):
    """Standard Ichimoku (9/26/52, displacement 26) for the scanner.

    ``span_a_raw``/``span_b_raw`` are the un-shifted values; the cloud that is
    drawn at bar ``i`` is ``raw[i - 26]``.
    """
    high, low = df["high"], df["low"]
    tenkan = (high.rolling(9).max() + low.rolling(9).min()) / 2.0
    kijun = (high.rolling(26).max() + low.rolling(26).min()) / 2.0
    span_a_raw = (tenkan + kijun) / 2.0
    span_b_raw = (high.rolling(52).max() + low.rolling(52).min()) / 2.0
    out = df.copy()
    out["tenkan"] = tenkan
    out["kijun"] = kijun
    out["span_a_raw"] = span_a_raw
    out["span_b_raw"] = span_b_raw
    out["span_a"] = span_a_raw.shift(26)
    out["span_b"] = span_b_raw.shift(26)
    return out


def _kt_drop_forming_bar(df, timeframe):
    """Keep closed candles only (drop the candle that is still forming)."""
    if df is None or df.empty:
        return df
    minutes = _timeframe_minutes(timeframe)
    now = pd.Timestamp.now(tz="Europe/Istanbul").tz_localize(None)  # df index = chart tz, naive
    last_open = pd.Timestamp(df.index[-1])
    if last_open + pd.Timedelta(minutes=minutes) > now:
        return df.iloc[:-1].copy()
    return df


def detect_kijun_tenkan_parallel(
    df,
    timeframe="30m",
    max_gap_pct=0.5,
    use_price_distance=True,
    use_candle_distance=True,
    use_span_a=True,
    use_span_b=True,
):
    """Return an event dict when the last two CLOSED candles satisfy:

    1. Tenkan and Kijun are both horizontal (flat) on those two candles and the
       gap between them is <= ``max_gap_pct`` percent of price.
    2. The lines are within 0..5 candles of Span A and/or Span B (whichever are
       ticked), measured by the ticked model(s):
         * price model  - |line level - span| <= 5 x average candle range;
         * candle model - the span reaches the line level within the next 0..5
           candles (the cloud is drawn 26 bars ahead, so this is known).
       Any ticked span x any ticked model is enough.
    """
    if df is None or len(df) < 52 + 26 + 5:
        return None
    closed = _kt_drop_forming_bar(df, timeframe)
    if closed is None or len(closed) < 52 + 26 + 5:
        return None
    ich = _kt_ichimoku_frame(closed)
    i = len(ich) - 1
    p = i - 1
    t_i, t_p = ich["tenkan"].iloc[i], ich["tenkan"].iloc[p]
    k_i, k_p = ich["kijun"].iloc[i], ich["kijun"].iloc[p]
    if any(pd.isna(v) for v in (t_i, t_p, k_i, k_p)):
        return None
    price = float(ich["close"].iloc[i])
    if price <= 0:
        return None

    # 1) horizontal + parallel, on the last two closed candles
    if not (np.isclose(t_i, t_p, rtol=1e-9, atol=0) and np.isclose(k_i, k_p, rtol=1e-9, atol=0)):
        return None
    gap_pct = abs(t_i - k_i) / price * 100.0
    if gap_pct > float(max_gap_pct):
        return None

    # 2) distance to the cloud
    level = (t_i + k_i) / 2.0
    spans_sel = []
    if use_span_a:
        spans_sel.append(("A", "span_a", "span_a_raw"))
    if use_span_b:
        spans_sel.append(("B", "span_b", "span_b_raw"))
    avg_range = float((ich["high"] - ich["low"]).iloc[-KT_AVG_RANGE_BARS:].mean())
    if not np.isfinite(avg_range) or avg_range <= 0:
        return None

    matches = []
    for name, col, raw_col in spans_sel:
        span_now = ich[col].iloc[i]
        if pd.isna(span_now):
            continue
        span_now = float(span_now)
        if use_price_distance:
            dist_candles = abs(level - span_now) / avg_range
            if dist_candles <= KT_MAX_CLOUD_CANDLES:
                matches.append({"span": name, "model": "price", "candles": float(dist_candles), "span_value": span_now})
        if use_candle_distance:
            raw = ich[raw_col]
            prev_sign = None
            for k in range(0, KT_MAX_CLOUD_CANDLES + 1):
                src = i + k - 26                       # raw index plotted at bar i+k
                if src < 0 or src > i:
                    break
                v = raw.iloc[src]
                if pd.isna(v):
                    continue
                v = float(v)
                diff = v - level
                sign = 0 if abs(diff) <= level * 1e-9 else (1 if diff > 0 else -1)
                if sign == 0 or (prev_sign is not None and sign != prev_sign):
                    matches.append({"span": name, "model": "candles", "candles": float(k), "span_value": v})
                    break
                prev_sign = sign
    if not matches:
        return None

    best = min(matches, key=lambda m: m["candles"])
    cloud_vals = [m["span_value"] for m in matches]
    a_now, b_now = ich["span_a"].iloc[i], ich["span_b"].iloc[i]
    if pd.notna(a_now) and pd.notna(b_now):
        top, bot = max(a_now, b_now), min(a_now, b_now)
        position = "above_cloud" if level > top else ("below_cloud" if level < bot else "inside_cloud")
    else:
        position = "near_cloud"
    return {
        "time": ich.index[i],
        "type": "KT-PARALLEL",
        "scan_mode": KT_PARALLEL_MODE,
        "timeframe": timeframe,
        "move_pct": 0.0,
        "crossed": [],
        "ratio": float(gap_pct),
        "age_bars": 0,
        "gap_pct": float(gap_pct),
        "level": float(level),
        "tenkan": float(t_i),
        "kijun": float(k_i),
        "cloud_position": position,
        "matches": matches,
        "best_span": best["span"],
        "best_model": best["model"],
        "best_candles": best["candles"],
        "avg_candle_range": avg_range,
    }


def scan_kijun_tenkan_parallel_symbols(
    symbols=None,
    timeframes=("30m", "1h"),
    max_gap_pct=0.5,
    use_price_distance=True,
    use_candle_distance=True,
    use_span_a=True,
    use_span_b=True,
    max_results=None,
    verbose=False,
    status_cb=None,
    progress_cb=None,
    hit_cb=None,
    stop_cb=None,
):
    symbols = usdt_symbols_only(list(symbols) if symbols is not None else get_swap_symbols())
    results, dfs = [], {}
    total = len(symbols)
    for pos, raw_symbol in enumerate(symbols, 1):
        if stop_cb and stop_cb():
            break
        symbol = resolve_symbol(raw_symbol) or raw_symbol
        try:
            for tf in timeframes:
                if stop_cb and stop_cb():
                    break
                if status_cb:
                    status_cb(f"Scanning {pos}/{total}: {symbol} [{tf}]")
                try:
                    df = fetch_ohlcv(symbol, timeframe=tf, limit=300)
                    if df is None or df.empty:
                        continue
                    df = _drop_future_live_bars(df, timeframe=tf, allowance_bars=1)
                    if df is None or df.empty:
                        continue
                    ev = detect_kijun_tenkan_parallel(
                        df, timeframe=tf, max_gap_pct=max_gap_pct,
                        use_price_distance=use_price_distance,
                        use_candle_distance=use_candle_distance,
                        use_span_a=use_span_a, use_span_b=use_span_b,
                    )
                except Exception as exc:
                    if verbose:
                        print(f"{symbol} [{tf}] scan error: {exc}")
                    continue
                if ev:
                    ev["symbol"] = symbol
                    ev["df_key"] = f"{symbol}|{tf}"
                    dfs[ev["df_key"]] = df
                    results.append(ev)
                    if hit_cb:
                        hit_cb(ev)
        finally:
            if progress_cb:
                progress_cb(pos, total)
    results.sort(key=lambda ev: (ev["symbol"], ev["timeframe"]))
    if max_results and max_results > 0:
        results = results[:max_results]
        keep = {ev["df_key"] for ev in results}
        dfs = {k: v for k, v in dfs.items() if k in keep}
    return results, dfs


def plot_kijun_tenkan_parallel_event(df, event, pad_bars=90, title_prefix=""):
    if df is None or df.empty or not event:
        return None
    tf = str(event.get("timeframe") or "30m")
    ich = _kt_ichimoku_frame(df)
    ts = _nearest_index(ich.index, event["time"])
    if ts is None:
        return None
    idx = ich.index.get_loc(ts)
    start = max(0, idx - pad_bars)
    sub = ich.iloc[start:].copy()
    ohlc = sub[["open", "high", "low", "close", "volume"]]
    marker = pd.Series(index=sub.index, dtype=float)
    marker.loc[ts] = sub.loc[ts, "close"]
    addplots = [
        mpf.make_addplot(sub["tenkan"], color="#00bcd4", width=1.2),
        mpf.make_addplot(sub["kijun"], color="#ff5252", width=1.2),
        mpf.make_addplot(sub["span_a"], color="#2ecc71", width=0.8),
        mpf.make_addplot(sub["span_b"], color="#e67e22", width=0.8),
        mpf.make_addplot(marker, type="scatter", marker="*", markersize=140, color="#ffd400"),
    ]
    fb = None
    try:
        a = sub["span_a"].to_numpy(dtype=float)
        b = sub["span_b"].to_numpy(dtype=float)
        fb = [
            dict(y1=a, y2=b, where=(a >= b), alpha=0.18, color="#2ecc71"),
            dict(y1=a, y2=b, where=(a < b), alpha=0.18, color="#e74c3c"),
        ]
    except Exception:
        fb = None
    note = (
        f"Kijun/Tenkan parallel | {tf}\n"
        f"gap: {event['gap_pct']:.3f}% | cloud: {event.get('cloud_position')}\n"
        f"Span {event.get('best_span')} via {event.get('best_model')} model: {event.get('best_candles'):.2f} candles"
    )
    kwargs = dict(
        type="candle", style=build_style(), addplot=addplots,
        title=f"{title_prefix} | {tf} | {event['time']:%m-%d %H:%M}",
        volume=True, mav=(), warn_too_much_data=50000, returnfig=True, figsize=(12, 6),
    )
    if fb:
        kwargs["fill_between"] = fb
    try:
        fig, axes = mpf.plot(ohlc, **kwargs)
    except Exception:
        kwargs.pop("fill_between", None)
        fig, axes = mpf.plot(ohlc, **kwargs)
    axes[0].text(
        0.01, 0.98, note, transform=axes[0].transAxes, va="top", ha="left",
        color="#dddddd", fontsize=9,
        bbox=dict(boxstyle="round", facecolor="#111111", edgecolor="#333333", alpha=0.8),
    )
    plt.close(fig)
    return fig


# ---------------------------------------------------------------------------
# Stoch RSI "zero" scanner ("ل - لگاریتم صفر")
# TradingView Stoch RSI: K=3, D=3, RSI length=14, Stochastic length=14, source=close.
# Condition: %K (blue line) <= 1 on the closed candle.
# ---------------------------------------------------------------------------
STOCH_RSI_ZERO_MODE = "stoch_rsi_zero"


def _tv_rma(values, length):
    """TradingView ta.rma: Wilder smoothing seeded with the SMA of the first ``length`` values."""
    v = np.asarray(values, dtype=float)
    out = np.full(len(v), np.nan)
    if len(v) < length:
        return out
    first = np.where(np.isfinite(v))[0]
    if len(first) == 0:
        return out
    s = first[0]
    if len(v) - s < length:
        return out
    out[s + length - 1] = np.mean(v[s:s + length])
    for i in range(s + length, len(v)):
        out[i] = (out[i - 1] * (length - 1) + v[i]) / length
    return out


def compute_stoch_rsi(close, k_smooth=3, d_smooth=3, rsi_length=14, stoch_length=14):
    """Stoch RSI exactly as TradingView's built-in: returns DataFrame[rsi, k, d]."""
    close = pd.Series(close, dtype=float)
    delta = close.diff()
    gain = delta.clip(lower=0).to_numpy(dtype=float, copy=True)
    loss = (-delta.clip(upper=0)).to_numpy(dtype=float, copy=True)
    gain[0] = loss[0] = np.nan
    avg_gain, avg_loss = _tv_rma(gain, rsi_length), _tv_rma(loss, rsi_length)
    with np.errstate(divide="ignore", invalid="ignore"):
        rs = avg_gain / avg_loss
        rsi = 100.0 - 100.0 / (1.0 + rs)
    rsi = np.where(avg_loss == 0, 100.0, rsi)            # no losses -> RSI 100
    rsi = np.where(np.isnan(avg_gain) | np.isnan(avg_loss), np.nan, rsi)
    rsi_s = pd.Series(rsi, index=close.index)
    lo = rsi_s.rolling(stoch_length).min()
    hi = rsi_s.rolling(stoch_length).max()
    rng = (hi - lo).replace(0.0, np.nan)                 # flat RSI window -> NaN like TradingView
    stoch = 100.0 * (rsi_s - lo) / rng
    k = stoch.rolling(k_smooth).mean()
    d = k.rolling(d_smooth).mean()
    return pd.DataFrame({"rsi": rsi_s, "k": k, "d": d}, index=close.index)


def detect_stoch_rsi_zero(df, timeframe="30m", k_max=1.0, use_forming_candle=False):
    """Event when %K of Stoch RSI is <= ``k_max`` (0 .. 1) on the last CLOSED candle
    (or on the still-forming candle when ``use_forming_candle`` is true)."""
    if df is None or len(df) < 120:
        return None
    work = df if use_forming_candle else _kt_drop_forming_bar(df, timeframe)
    if work is None or len(work) < 120:
        return None
    sr = compute_stoch_rsi(work["close"])
    k, d, rsi = sr["k"].iloc[-1], sr["d"].iloc[-1], sr["rsi"].iloc[-1]
    if pd.isna(k) or float(k) > float(k_max):
        return None
    return {
        "time": work.index[-1],
        "type": "STOCH-RSI-0",
        "scan_mode": STOCH_RSI_ZERO_MODE,
        "timeframe": timeframe,
        "move_pct": 0.0,
        "crossed": [],
        "ratio": float(k),
        "age_bars": 0,
        "k": float(k),
        "d": None if pd.isna(d) else float(d),
        "rsi": None if pd.isna(rsi) else float(rsi),
        "close": float(work["close"].iloc[-1]),
        "forming": bool(use_forming_candle),
    }


def scan_stoch_rsi_zero_symbols(
    symbols=None,
    timeframe="30m",
    k_max=1.0,
    use_forming_candle=False,
    max_results=None,
    verbose=False,
    status_cb=None,
    progress_cb=None,
    hit_cb=None,
    stop_cb=None,
):
    symbols = usdt_symbols_only(list(symbols) if symbols is not None else get_swap_symbols())
    results, dfs = [], {}
    total = len(symbols)
    for pos, raw_symbol in enumerate(symbols, 1):
        if stop_cb and stop_cb():
            break
        symbol = resolve_symbol(raw_symbol) or raw_symbol
        if status_cb:
            status_cb(f"Scanning {pos}/{total}: {symbol} [{timeframe}]")
        try:
            df = fetch_ohlcv(symbol, timeframe=timeframe, limit=400)
            if df is not None and not df.empty:
                df = _drop_future_live_bars(df, timeframe=timeframe, allowance_bars=1)
            if df is not None and not df.empty:
                ev = detect_stoch_rsi_zero(df, timeframe=timeframe, k_max=k_max,
                                           use_forming_candle=use_forming_candle)
                if ev:
                    ev["symbol"] = symbol
                    ev["df_key"] = f"{symbol}|{timeframe}"
                    dfs[ev["df_key"]] = df
                    results.append(ev)
                    if hit_cb:
                        hit_cb(ev)
        except Exception as exc:
            if verbose:
                print(f"{symbol} [{timeframe}] scan error: {exc}")
        finally:
            if progress_cb:
                progress_cb(pos, total)
    results.sort(key=lambda ev: (ev["k"], ev["symbol"]))
    if max_results and max_results > 0:
        results = results[:max_results]
        keep = {ev["df_key"] for ev in results}
        dfs = {k: v for k, v in dfs.items() if k in keep}
    return results, dfs


def plot_stoch_rsi_zero_event(df, event, pad_bars=120, title_prefix=""):
    """Candles + Stoch RSI panel (K blue, D orange) for one result."""
    if df is None or df.empty or not event:
        return None
    tf = str(event.get("timeframe") or "30m")
    work = df if event.get("forming") else _kt_drop_forming_bar(df, tf)
    if work is None or work.empty:
        return None
    sr = compute_stoch_rsi(work["close"])
    sub = work.iloc[-pad_bars:]
    srs = sr.iloc[-pad_bars:]
    x = np.arange(len(sub))
    o, h, l, c = (sub[col].to_numpy(float) for col in ("open", "high", "low", "close"))
    up, dn = "#00c087", "#f6465d"
    colors = np.where(c >= o, up, dn)
    bg, fg, grid = "#000000", "#d0d4dc", "#1c2230"
    fig, (ax, ax2) = plt.subplots(2, 1, figsize=(12, 7), sharex=True,
                                  gridspec_kw={"height_ratios": [3, 1.6], "hspace": 0.05})
    fig.patch.set_facecolor(bg)
    for a in (ax, ax2):
        a.set_facecolor(bg)
        a.grid(True, color=grid, linewidth=0.6)
        a.tick_params(colors=fg, labelsize=8)
        for sp in a.spines.values():
            sp.set_color(grid)
    ax.vlines(x, l, h, colors=colors, linewidth=0.8)
    body_lo, body_hi = np.minimum(o, c), np.maximum(o, c)
    body_hi = np.where(body_hi - body_lo < 1e-12, body_lo + (h - l) * 0.02 + 1e-12, body_hi)
    ax.bar(x, body_hi - body_lo, bottom=body_lo, width=0.7, color=colors)
    ax.yaxis.tick_right()
    ax.set_title(f"{title_prefix} | {tf} | Stoch RSI K={event['k']:.2f}", color=fg, fontsize=11, loc="left")

    ax2.plot(x, srs["k"].to_numpy(float), color="#2962ff", linewidth=1.4, label="K")
    ax2.plot(x, srs["d"].to_numpy(float), color="#ff9800", linewidth=1.2, label="D")
    for lvl in (0, 20, 80, 100):
        ax2.axhline(lvl, color="#555555", linewidth=0.7, linestyle="--")
    ax2.axhspan(0, 20, color="#2962ff", alpha=0.08)
    ax2.set_ylim(-5, 105)
    ax2.yaxis.tick_right()
    ax2.legend(loc="upper left", fontsize=8, facecolor=bg, edgecolor=grid, labelcolor=fg, ncol=2)
    step = max(1, len(sub) // 8)
    ticks = list(range(0, len(sub), step))
    ax2.set_xticks(ticks)
    ax2.set_xticklabels([f"{sub.index[t]:%m-%d %H:%M}" for t in ticks], fontsize=8, color=fg)
    ax.axvline(len(sub) - 1, color="#ffd400", linewidth=0.8, linestyle=":")
    ax2.axvline(len(sub) - 1, color="#ffd400", linewidth=0.8, linestyle=":")
    plt.close(fig)
    return fig


def scan_three_line_full_body_symbols(
    symbols=None,
    timeframe="5m",
    days=3,
    lookback_bars=3,
    max_results=None,
    scan_mode="three_line_full_body",
    verbose=False,
    status_cb=None,
    progress_cb=None,
    hit_cb=None,
    stop_cb=None,
    require_japanese_candle=False,
    japanese_recent_bars=96,
):
    symbols = usdt_symbols_only(list(symbols) if symbols is not None else get_swap_symbols())
    results = []
    dfs = {}
    total = len(symbols)
    lookback_bars = max(1, int(lookback_bars or 1))

    for pos, raw_symbol in enumerate(symbols, 1):
        if stop_cb and stop_cb():
            break
        symbol = resolve_symbol(raw_symbol) or raw_symbol
        if status_cb:
            status_cb(f"Scanning {pos}/{total}: {symbol}")
        try:
            minutes = _timeframe_minutes(timeframe)
            bars_per_day = int(1440 / minutes)
            target_bars = max(days * bars_per_day, lookback_bars + 600)
            if target_bars <= 1000:
                df = fetch_ohlcv(symbol, timeframe=timeframe, limit=target_bars)
            else:
                df = fetch_last_days_tf(
                    symbol,
                    days=days,
                    timeframe=timeframe,
                    extra_days=2,
                    verbose=verbose,
                )
            if df.empty:
                continue
            df = _drop_future_live_bars(df, timeframe=timeframe, allowance_bars=1)
            if df.empty:
                continue
            df = compute_indicators(df)
            symbol_hits = []
            if scan_mode == "harmonic_patterns":
                symbol_hits = detect_harmonic_patterns(df, lookback_bars=lookback_bars)
                for event in symbol_hits:
                    event["symbol"] = symbol
                    event["timeframe"] = timeframe
                    event["scan_mode"] = scan_mode
            elif scan_mode == "continuation_patterns":
                symbol_hits = detect_continuation_patterns(df, lookback_bars=lookback_bars)
                # One actionable continuation report per coin. The detector ranks
                # early PRE-BREAKOUT structures first, so repeated near-identical
                # windows no longer flood the result list.
                if symbol_hits:
                    # v10 alert policy: this screen is an EARLY-WARNING scanner.
                    # Do not surface stale BREAKOUT/CONFIRMED BREAKOUT events as new signals.
                    pre = [e for e in symbol_hits if str(e.get("pattern_state", "")).upper() == "PRE-BREAKOUT"]
                    symbol_hits = pre[:1]
                for event in symbol_hits:
                    event["symbol"] = symbol
                    event["timeframe"] = timeframe
                    event["scan_mode"] = scan_mode
            else:
                lines = _three_line_series(df)
                start = max(0, len(df) - lookback_bars)
                for i in range(start, len(df)):
                    if stop_cb and stop_cb():
                        break
                    event = _scan_event_at(df, i, lines, scan_mode)
                    if not event:
                        continue
                    event["symbol"] = symbol
                    event["timeframe"] = timeframe
                    event["scan_mode"] = scan_mode
                    symbol_hits.append(event)
            if symbol_hits and require_japanese_candle:
                filtered_hits = []
                for event in symbol_hits:
                    try:
                        event_pos = df.index.get_indexer([event.get("time")], method="nearest")[0]
                    except Exception:
                        event_pos = len(df) - 1
                    try:
                        best = _japanese_confirmation_for_event(df, event, recent_bars=japanese_recent_bars)
                    except Exception as jc_exc:
                        if verbose:
                            print(f"{symbol} Japanese detector error: {type(jc_exc).__name__}: {jc_exc}")
                        best = None
                    if best:
                        event["japanese_candles"] = [best]
                        event["japanese_candle_names"] = [best["name"]]
                        event["japanese_confirmation_score"] = best.get("confirmation_score")
                        filtered_hits.append(event)
                if verbose and not filtered_hits and symbol_hits:
                    print(f"{symbol}: {len(symbol_hits)} PRE-BREAKOUT continuation hit(s), but no Japanese morphology inside their active structures")
                symbol_hits = filtered_hits
            if symbol_hits:
                dfs[symbol] = df
                for event in symbol_hits:
                    results.append(event)
                    if hit_cb:
                        hit_cb(event)
        except Exception as exc:
            if verbose:
                print(f"{symbol} scan error: {exc}")
        finally:
            if progress_cb:
                progress_cb(pos, total)

    results.sort(key=lambda ev: (ev["time"], ev["symbol"]), reverse=True)
    if max_results and max_results > 0:
        results = results[:max_results]
        keep = {ev["symbol"] for ev in results}
        dfs = {sym: df for sym, df in dfs.items() if sym in keep}
    return results, dfs


def plot_three_line_overview(df, events, title):
    if df is None or df.empty or not events:
        return None
    markers = pd.Series(index=df.index, dtype=float)
    for ev in events:
        ts = _nearest_index(df.index, ev["time"])
        if ts is None:
            continue
        markers.loc[ts] = df.loc[ts, "close"]
    addplots = build_addplots(df)
    addplots.append(
        mpf.make_addplot(markers, type="scatter", marker="*", markersize=80, color="#ffd400")
    )
    fig, axes = mpf.plot(
        df,
        type="candle",
        style=build_style(),
        addplot=addplots,
        title=title,
        volume=True,
        mav=(),
        warn_too_much_data=50000,
        returnfig=True,
        figsize=(12, 6),
    )
    draw_overlay(axes[0], df.iloc[-1])
    plt.close(fig)
    return fig


def plot_three_line_event(df, event, pad_bars=40, title_prefix="3-Line Full Body"):
    if df is None or df.empty or not event:
        return None
    ts = _nearest_index(df.index, event["time"])
    if ts is None:
        return None
    idx = df.index.get_loc(ts)
    start = max(0, idx - pad_bars)
    end = min(len(df) - 1, idx + pad_bars)
    sub = df.iloc[start : end + 1].copy()
    s = pd.Series(index=sub.index, dtype=float)
    s.loc[ts] = sub.loc[ts, "close"]
    addplots = build_addplots(sub)
    addplots.append(
        mpf.make_addplot(s, type="scatter", marker="*", markersize=140, color="#ffd400")
    )
    note = (
        f"کندل: {event['time']:%Y-%m-%d %H:%M}\n"
        f"نوع: {event['type']} | نسبت بدنه: {event['ratio']}\n"
        f"خطوط شکسته: {', '.join(event['crossed'])}\n"
        f"حرکت تا برگشت: {event['move_pct']:.2f}%"
    )
    fig, axes = mpf.plot(
        sub,
        type="candle",
        style=build_style(),
        addplot=addplots,
        title=f"{title_prefix} | {event['time']:%m-%d %H:%M}",
        volume=True,
        mav=(),
        warn_too_much_data=50000,
        returnfig=True,
        figsize=(12, 6),
    )
    draw_overlay(axes[0], sub.iloc[-1])
    axes[0].text(
        0.01,
        0.98,
        note,
        transform=axes[0].transAxes,
        va="top",
        ha="left",
        color="#dddddd",
        fontsize=9,
        bbox=dict(boxstyle="round", facecolor="#111111", edgecolor="#333333", alpha=0.8),
    )
    plt.close(fig)
    return fig


def plot_three_line_event(df, event, pad_bars=40, title_prefix="3-Line Full Body"):
    if df is None or df.empty or not event:
        return None
    if event.get("scan_mode") == STOCH_RSI_ZERO_MODE:
        return plot_stoch_rsi_zero_event(df, event, pad_bars=max(pad_bars, 120), title_prefix=title_prefix)
    if event.get("scan_mode") == KT_PARALLEL_MODE:
        return plot_kijun_tenkan_parallel_event(df, event, pad_bars=max(pad_bars, 90), title_prefix=title_prefix)
    if event.get("scan_mode") == "continuation_patterns":
        timeframe = str(event.get("timeframe") or "30m")
        clean = _drop_future_live_bars(df, timeframe=timeframe, allowance_bars=1)
        if clean is not None and not clean.empty:
            df = clean
        # If a stale/future event timestamp slipped in from a prior scan cache,
        # clamp the detail view to the newest real bar instead of showing an empty future chart.
        try:
            et = pd.Timestamp(event.get("time"))
            last_real = pd.Timestamp(df.index[-1])
            if et > last_real + pd.Timedelta(minutes=_timeframe_minutes(timeframe)):
                event = dict(event)
                event["time"] = df.index[-1]
        except Exception:
            pass
    ts = _nearest_index(df.index, event["time"])
    if ts is None:
        return None
    idx = df.index.get_loc(ts)
    start = max(0, idx - pad_bars)
    end = min(len(df) - 1, idx + pad_bars)
    sub = df.iloc[start : end + 1].copy()

    marker = pd.Series(index=sub.index, dtype=float)
    marker.loc[ts] = sub.loc[ts, "close"]
    is_continuation = event.get("scan_mode") == "continuation_patterns"
    addplots = [] if is_continuation else build_addplots(sub)
    if not is_continuation:
        addplots.append(
            mpf.make_addplot(marker, type="scatter", marker="*", markersize=140, color="#ffd400")
        )

    level_parts = []
    if event.get("entry_price") is not None:
        level_parts.append(f"Entry: {event['entry_price']:.6f}")
    if event.get("target_price") is not None:
        level_parts.append(f"Target: {event['target_price']:.6f}")
    if event.get("target2_price") is not None:
        level_parts.append(f"Target 2: {event['target2_price']:.6f}")
    if event.get("stop_price") is not None:
        level_parts.append(f"Stop: {event['stop_price']:.6f}")
    if event.get("risk_reward") is not None:
        level_parts.append(f"R/R: {event['risk_reward']:.2f}")
    if event.get("prz_low") is not None and event.get("prz_high") is not None:
        level_parts.append(f"PRZ: {event['prz_low']:.6f} - {event['prz_high']:.6f}")

    pattern_part = f"\nPattern: {event.get('pattern')}" if event.get("pattern") else ""
    if event.get("harmonic_ratios"):
        ratio_txt = ", ".join(f"{k}={v:.3f}" for k, v in event["harmonic_ratios"].items())
        pattern_part += f"\nRatios: {ratio_txt}"
    levels_part = "\n" + "\n".join(level_parts) if level_parts else ""
    if event.get("scan_mode") == "harmonic_patterns":
        metric_label = "Quality"
    elif is_continuation:
        metric_label = "Pattern width"
    else:
        metric_label = "Body ratio"
    if is_continuation:
        note = (
            f"Candle: {event['time']:%Y-%m-%d %H:%M}\n"
            f"Pattern: {event.get('pattern', '-')} | {event.get('pattern_state', '-')}\n"
            f"Window: {event.get('pattern_window', '-')} bars | Fit: {event.get('line_fit_score', '-')}"
        )
    else:
        note = (
            f"Candle: {event['time']:%Y-%m-%d %H:%M}\n"
            f"Type: {event['type']} | {metric_label}: {event['ratio']}\n"
            f"Lines/Pattern: {', '.join(event['crossed'])}\n"
            f"Move until reversal: {event['move_pct']:.2f}%"
            f"{pattern_part}{levels_part}"
        )

    fig, axes = mpf.plot(
        sub,
        type="candle",
        style=build_style(),
        addplot=addplots,
        title=f"{title_prefix} | {event['time']:%m-%d %H:%M}",
        volume=(not is_continuation),
        mav=(),
        warn_too_much_data=50000,
        returnfig=True,
        figsize=(12, 6),
    )
    if not is_continuation:
        draw_overlay(axes[0], sub.iloc[-1])
    ax = axes[0]
    if is_continuation:
        try:
            ax.set_xlim(-1, max(len(sub), 2))
            ax.relim()
            ax.autoscale_view(scalex=False, scaley=True)
        except Exception:
            pass

    for line in event.get("pattern_lines", []) or []:
        raw_x1 = int(line["x1"]) - start
        raw_x2 = int(line["x2"]) - start
        x1 = max(0, raw_x1)
        x2 = min(len(sub) - 1, raw_x2)
        if x2 < 0 or x1 > len(sub) - 1:
            continue
        y1 = line["y1"]
        y2 = line["y2"]
        if x1 != raw_x1 or x2 != raw_x2:
            dx = raw_x2 - raw_x1
            if dx != 0:
                slope = (line["y2"] - line["y1"]) / dx
                y1 = line["y1"] + slope * (x1 - raw_x1)
                y2 = line["y1"] + slope * (x2 - raw_x1)
        color = line.get("color", "#4fa3ff")
        ax.plot([x1, x2], [y1, y2], color=color, linewidth=1.8, linestyle="--")

    for pivot in event.get("pivots", []) or []:
        px = int(pivot["index"]) - start
        if px < 0 or px > len(sub) - 1:
            continue
        py = float(pivot["price"])
        # A small pivot dot is enough; H1/L1 text made the candle area noisy.
        ax.scatter([px], [py], color="#ffd400", s=20, zorder=5)

    for key, label, color in [
        ("entry_price", "ENTRY", "#00c087"),
        ("target_price", "TARGET", "#4fa3ff"),
        ("target2_price", "TARGET2", "#00bcd4"),
        ("stop_price", "STOP", "#ffb74d"),
    ]:
        price = event.get(key)
        if price is None:
            continue
        ax.axhline(price, color=color, linewidth=0.9, linestyle=":", alpha=0.65)

    # Signal values are intentionally kept off the chart in v7.
    # The GUI renders them in the dedicated Signal tab below the chart.

    # v9: when ADD Japanese Candle is active, mark the exact candle(s) that
    # satisfied the confirmation filter.  Ellipses are deliberately hollow so
    # the candle body/wick remains readable, matching the approved UI mock-up.
    if is_continuation and event.get("japanese_candles"):
        try:
            from matplotlib.patches import Ellipse
            yr = float(sub["high"].max() - sub["low"].min()) or 1.0
            for hit in event.get("japanese_candles", []):
                t0 = _nearest_index(sub.index, hit.get("start_time", hit.get("time")))
                t1 = _nearest_index(sub.index, hit.get("time"))
                if t0 is None or t1 is None:
                    continue
                x0, x1 = sub.index.get_loc(t0), sub.index.get_loc(t1)
                lo = float(sub.iloc[min(x0,x1):max(x0,x1)+1]["low"].min())
                hi = float(sub.iloc[min(x0,x1):max(x0,x1)+1]["high"].max())
                xc = (x0+x1)/2.0; yc=(lo+hi)/2.0
                ell = Ellipse((xc,yc), width=max(1.15, abs(x1-x0)+1.35),
                              height=max((hi-lo)*1.55, yr*0.045), fill=False,
                              edgecolor="#ffe600", linewidth=1.8, zorder=8)
                ax.add_patch(ell)
                # Show the actual detected formation, not an ambiguous "JC" tag.
                jp_label = str(hit.get("name", "Japanese Candle"))
                ax.annotate(jp_label, (xc, hi), xytext=(0,8), textcoords="offset points",
                            ha="center", va="bottom", color="#ffe600", fontsize=8,
                            fontweight="bold", zorder=9,
                            bbox=dict(boxstyle="round,pad=0.18", fc="#111111", ec="#ffe600", alpha=.9))
        except Exception:
            pass

    # Keep continuation charts clean: all metadata lives in the panels below.
    if not is_continuation:
        ax.text(0.01,0.98,note,transform=ax.transAxes,va="top",ha="left",
                color="#dddddd",fontsize=9,
                bbox=dict(boxstyle="round",facecolor="#111111",edgecolor="#333333",alpha=0.8))
    if is_continuation:
        fig._continuation_event = dict(event)
    plt.close(fig)
    return fig


def blackline_live_status(symbol, side, lookback_bars=3, stage_window=500, days=5):
    resolved = resolve_symbol(symbol) or symbol
    df5 = fetch_last_days_tf(resolved, days=days, timeframe="5m", extra_days=1, verbose=False)
    if df5.empty:
        return {"status": "nodata", "symbol": resolved}
    df5 = compute_indicators(df5)

    # build 4h yellow target
    df4h = (
        df5.resample("4h")
        .agg({"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"})
        .dropna()
    )
    if not df4h.empty:
        df4h = compute_indicators(df4h)
        yellow_4h = df4h["ema_67"].reindex(df5.index, method="ffill")
    else:
        yellow_4h = pd.Series(index=df5.index, dtype=float)

    last_black = df5["dema_264"].iloc[-1]
    last_white = df5["ema_264"].iloc[-1]
    if side == "LONG" and not (last_black < last_white):
        return {
            "status": "align",
            "symbol": resolved,
            "message": "خط سیاه پایین خط سفید نیست.",
        }
    if side == "SHORT" and not (last_black > last_white):
        return {
            "status": "align",
            "symbol": resolved,
            "message": "خط سیاه بالای خط سفید نیست.",
        }

    # Only scan the recent window for stage-1 events. Older signals are treated as stale.
    scan_start = max(1, len(df5) - int(stage_window))
    max_wait = 200
    fb_idx = None
    for i in range(scan_start, len(df5)):
        row = df5.iloc[i]
        black = row["dema_264"]
        white = row["ema_264"]
        if side == "LONG" and not (black < white):
            continue
        if side == "SHORT" and not (black > white):
            continue
        if _full_body_break(row, black, side):
            fb_idx = i

    if fb_idx is None:
        return {
            "status": "waiting_fullbody",
            "symbol": resolved,
            "message": "در انتظار تایید شکست خط سیاه توسط کندل فول بادی هستیم!",
        }

    fb_row = df5.iloc[fb_idx]
    fb_time = df5.index[fb_idx]
    fb_info = analyze_candle(fb_row["open"], fb_row["high"], fb_row["low"], fb_row["close"])
    if len(df5) - 1 - fb_idx > max_wait:
        return {
            "status": "waiting_fullbody",
            "symbol": resolved,
            "message": "در انتظار تایید شکست خط سیاه توسط کندل فول بادی هستیم!",
        }

    cross_idx = None
    # stage-2: EMA27/67 confirmation AFTER the full-body break.
    # If EMAs are already in the correct alignment at fb_idx, treat stage-2 as satisfied
    # even if the cross happened earlier (common in trending markets).
    for j in range(fb_idx + 1, min(len(df5), fb_idx + 1 + max_wait)):
        if side == "LONG" and _cross_up(df5["ema_27"], df5["ema_67"], j):
            cross_idx = j
            break
        if side == "SHORT" and _cross_down(df5["ema_27"], df5["ema_67"], j):
            cross_idx = j
            break
    if cross_idx is None:
        ema_fast = df5["ema_27"].iloc[fb_idx]
        ema_slow = df5["ema_67"].iloc[fb_idx]
        ema_aligned = (ema_fast > ema_slow) if side == "LONG" else (ema_fast < ema_slow)
        if ema_aligned:
            cross_idx = fb_idx
    if cross_idx is None:
        fig = plot_blackline_snapshot(
            df5,
            title=f"{resolved} 5m - stage (full-body break)",
            markers=[
                {
                    "time": fb_time,
                    "price": fb_row["close"],
                    "marker": "*",
                    "color": "#ffd400",
                    "size": 140,
                }
            ],
            note=f"کندل فول بادی @ {fb_time:%Y-%m-%d %H:%M}",
        )
        return {
            "status": "waiting_ema",
            "symbol": resolved,
            "message": "کندل فول بادی خط سیاه رو شکسته! در انتظار تایید شکست خط 27/67 هستیم.",
            "fb_time": fb_time,
            "fig": fig,
        }

    bw_idx = None
    for k in range(cross_idx, min(len(df5), cross_idx + max_wait)):
        if side == "LONG" and _cross_up(df5["dema_264"], df5["ema_264"], k):
            if df5["dema_264"].iloc[k] > df5["ema_264"].iloc[k]:
                bw_idx = k
                break
        if side == "SHORT" and _cross_down(df5["dema_264"], df5["ema_264"], k):
            if df5["dema_264"].iloc[k] < df5["ema_264"].iloc[k]:
                bw_idx = k
                break
    if bw_idx is None:
        cross_msg = "از پایین" if side == "LONG" else "از بالا"
        cross_time = df5.index[cross_idx]
        # If stage-2 was satisfied by alignment (no fresh cross after fb), don't claim a new cross event.
        aligned_only = (cross_idx == fb_idx)
        if aligned_only:
            cross_msg = None
        note_txt = (
            f"EMA27/67 aligned @ {cross_time:%Y-%m-%d %H:%M}"
            if aligned_only
            else f"EMA27/67 cross @ {cross_time:%Y-%m-%d %H:%M}"
        )
        msg_txt = (
            "EMA27/67 already aligned; waiting black/white cross."
            if aligned_only
            else None
        )
        if aligned_only:
            fig = plot_blackline_snapshot(
                df5,
                title=f"{resolved} 5m - stage (EMA aligned)",
                markers=[
                    {
                        "time": fb_time,
                        "price": fb_row["close"],
                        "marker": "*",
                        "color": "#ffd400",
                        "size": 120,
                    },
                    {
                        "time": cross_time,
                        "price": df5.iloc[cross_idx]["close"],
                        "marker": "o",
                        "color": "#4fa3ff",
                        "size": 120,
                    },
                ],
                note=note_txt,
            )
            return {
                "status": "waiting_bw",
                "symbol": resolved,
                "message": msg_txt,
                "fb_time": fb_time,
                "fig": fig,
            }
        fig = plot_blackline_snapshot(
            df5,
            title=f"{resolved} 5m - stage (EMA cross)",
            markers=[
                {
                    "time": fb_time,
                    "price": fb_row["close"],
                    "marker": "*",
                    "color": "#ffd400",
                    "size": 120,
                },
                {
                    "time": cross_time,
                    "price": df5.iloc[cross_idx]["close"],
                    "marker": "o",
                    "color": "#4fa3ff",
                    "size": 120,
                },
            ],
            note=f"کراس EMA27/67 @ {cross_time:%Y-%m-%d %H:%M}",
        )
        return {
            "status": "waiting_bw",
            "symbol": resolved,
            "message": f"خط 27 {cross_msg} خط 67 رو شکسته! در انتظار کراس خط سیاه/سفید هستیم.",
            "fb_time": fb_time,
            "fig": fig,
        }

    if len(df5) - 1 - bw_idx > lookback_bars:
        return {
            "status": "stale",
            "symbol": resolved,
            "message": "سیگنال قبلی است و تازه نیست.",
        }

    entry_time = df5.index[bw_idx]
    entry_price = df5.iloc[bw_idx]["close"]
    stop_raw = fb_row["low"] if side == "LONG" else fb_row["high"]
    stop_price = stop_raw * (0.999 if side == "LONG" else 1.001)
    final_target = yellow_4h.iloc[bw_idx] if not yellow_4h.empty else None

    line = "LONG" if side == "LONG" else "SHORT"
    ema_note = "" if cross_idx != fb_idx else "Note: EMA27/67 were already aligned at the full-body candle.\n"
    target_txt = f"{final_target:.6f}" if final_target is not None else "نامشخص"
    signal_text = (
        f"{ema_note}"
        f"سیگنال {line}\n"
        f"نماد: {resolved}\n"
        f"کندل فول بادی: {fb_time:%Y-%m-%d %H:%M} | نسبت بدنه {fb_info['ratio']}\n"
        f"شکست EMA27/EMA67: {df5.index[cross_idx]:%Y-%m-%d %H:%M}\n"
        f"ورود اول در قیمت {entry_price:.6f} در جهت {line} انجام شد!\n"
        f"استاپ: {stop_price:.6f}\n"
        f"سیو سود: هر 2% یک پله\n"
        f"هدف نهایی (خط زرد 4h): {target_txt}\n"
        f"خروج اضطراری: کراس معکوس خط سیاه/سفید"
    )

    fig = plot_blackline_snapshot(
        df5,
        title=f"{resolved} 5m - LIVE {side} signal",
        markers=[
            {
                "time": entry_time,
                "price": entry_price,
                "marker": "^" if side == "LONG" else "v",
                "color": "#00c087" if side == "LONG" else "#f6465d",
                "size": 140,
            },
            {
                "time": fb_time,
                "price": fb_row["close"],
                "marker": "*",
                "color": "#ffd400",
                "size": 140,
            },
        ],
        note=signal_text,
    )

    return {
        "status": "signal",
        "symbol": resolved,
        "time": entry_time,
        "price": entry_price,
        "stop": stop_price,
        "final_target": final_target,
        "message": signal_text,
        "fig": fig,
    }


def plot_elliott_signals(
    df,
    symbol,
    timeframe,
    impulses,
    days=None,
    title_suffix="",
    show_all_waves=False,
    impulses_all=None,
):
    if df.empty:
        return

    wave3_signals = build_wave3_signals(df, impulses)
    ell_long = pd.Series(index=df.index, dtype=float)
    ell_short = pd.Series(index=df.index, dtype=float)
    for s in wave3_signals:
        if s["side"] == "LONG":
            ell_long.loc[s["ts"]] = s["price"]
        else:
            ell_short.loc[s["ts"]] = s["price"]

    title_days = f"{days} day(s)" if days is not None else ""
    title_extra = f" {title_suffix}".strip()
    title_bits = " ".join([b for b in [title_days, title_extra] if b])

    fig, axes = mpf.plot(
        df,
        type="candle",
        style=build_style(),
        addplot=build_addplots(
            df,
            elliott_long=ell_long,
            elliott_short=ell_short,
        ),
        title=f"{symbol} {timeframe} - Elliott Waves 1-5 ({title_bits})",
        volume=True,
        mav=(),
        warn_too_much_data=50000,
        returnfig=True,
        figsize=(14, 8),
    )
    draw_overlay(axes[0], df.iloc[-1])
    annotate_elliott_impulses(axes[0], impulses)

    impulse_trades = []
    for imp in impulses:
        waves = imp.get("waves", [])
        if len(waves) < 5:
            continue
        w1, w2, w3, w4, w5 = waves
        entry_idx = w2[1]
        exit_idx = w5[1]
        entry_price = w2[2]
        exit_price = w5[2]
        tp1_idx = w3[1]
        tp1_price = w3[2]
        tp2_idx = w5[1]
        tp2_price = w5[2]
        stop_idx = imp["start_idx"]
        stop_price = imp["start_price"]
        side = imp["side"]
        if side == "LONG":
            pnl_pct = (exit_price / entry_price - 1) * 100
        else:
            pnl_pct = (entry_price / exit_price - 1) * 100
        impulse_trades.append(
            {
                "side": side,
                "entry_time": df.index[entry_idx],
                "entry_price": entry_price,
                "exit_time": df.index[exit_idx],
                "exit_price": exit_price,
                "pnl_pct": pnl_pct,
                "reason": "IMPULSE",
                "exit_kind": "TP2",
                "tp1_time": df.index[tp1_idx],
                "tp1_price": tp1_price,
                "tp2_time": df.index[tp2_idx],
                "tp2_price": tp2_price,
                "stop_time": df.index[stop_idx],
                "stop_price": stop_price,
            }
        )

    left = 0.06
    gap = 0.02
    list_width = 0.22
    right_margin = 0.02
    main_width = max(0.55, 1.0 - left - gap - list_width - right_margin)
    for ax in axes:
        pos = ax.get_position()
        ax.set_position([left, pos.y0, main_width, pos.height])

    ax_list = fig.add_axes([left + main_width + gap, 0.10, list_width, 0.80])
    try:
        attach_trade_list_interaction(
            fig,
            axes[0],
            ax_list,
            df,
            impulse_trades,
            open_pos=None,
            base_scatters=None,
        )
    except Exception as exc:
        print(f"Warning: list interaction disabled due to error: {exc}")

    summary_text = f"Impulses: {len(impulses)} | Wave3 signals: {len(wave3_signals)}"
    draw_summary_box(axes[0], summary_text)
    plt.show()

    if show_all_waves and impulses_all is not None:
        fig2, axes2 = mpf.plot(
            df,
            type="candle",
            style=build_style(),
            addplot=build_addplots(df),
            title=f"{symbol} {timeframe} - Elliott All Waves (loose)",
            volume=True,
            mav=(),
            warn_too_much_data=50000,
            returnfig=True,
            figsize=(14, 8),
        )
        draw_overlay(axes2[0], df.iloc[-1])
        annotate_elliott_impulses(axes2[0], impulses_all)
        plt.show()


def scan_elliott_futures_live(
    timeframes=None,
    lookback_bars=3,
    verbose=False,
    plot_hits=True,
    return_hits=False,
    status_cb=None,
    progress_cb=None,
    hit_cb=None,
    stop_cb=None,
    days_override=None,
    pre_mode=False,
    symbols_override=None,
    categories=None,
):
    if timeframes is None:
        timeframes = ["1m", "5m", "15m", "30m", "1h", "4h", "1d"]

    days_map = {
        "1m": 2,
        "5m": 5,
        "15m": 10,
        "30m": 10,
        "1h": 30,
        "4h": 60,
        "1d": 120,
    }
    if days_override is not None:
        try:
            days_override = int(days_override)
        except Exception:
            days_override = None

    symbols = get_swap_symbols()
    if not symbols:
        print("No futures symbols found.")
        return

    swap_set = set(symbols)

    if symbols_override:
        requested = []
        for raw in symbols_override:
            sym = resolve_symbol(raw)
            if sym in swap_set:
                requested.append(sym)
        symbols = requested
        if not symbols:
            print("No matching futures symbols for provided list.")
            return

    categories = [c.lower() for c in categories] if categories else []
    if categories and "future" not in categories and "all" not in categories:
        symbols = filter_symbols_by_categories(symbols, categories)
        if not symbols:
            print("No symbols matched selected categories.")
            return

    header = (
        f"\nScanning {len(symbols)} MEXC futures symbols for LIVE Elliott signals "
        f"across {len(timeframes)} timeframes..."
    )
    print(header)
    print("- Live = Wave3 start within last", lookback_bars, "bars")
    print("- Uses strict impulses; falls back to loose when none found")
    if days_override is not None:
        print(f"- Days override: {days_override} (all timeframes)")
    else:
        print("- Days per timeframe:", ", ".join([f"{tf}:{days_map.get(tf, 10)}" for tf in timeframes]))
    if status_cb:
        status_cb(header)

    hits = 0
    checked = 0
    total = len(symbols) * len(timeframes)
    if progress_cb:
        progress_cb(0, total)
    results = []
    stopped = False
    for sym in symbols:
        if stop_cb and stop_cb():
            stopped = True
            break
        for tf in timeframes:
            if stop_cb and stop_cb():
                stopped = True
                break
            checked += 1
            days = days_override if days_override is not None else days_map.get(tf, 10)
            try:
                df = fetch_last_days_tf(sym, days=days, timeframe=tf, extra_days=2, verbose=False)
                if df.empty:
                    continue

                if pre_mode:
                    pre_signals = detect_elliott_next_wave_alerts(df, lookback_bars=lookback_bars)
                    if not pre_signals:
                        continue
                    metrics_list = []
                    for s in pre_signals:
                        trigger=s.get("trigger")
                        if trigger is not None:
                            dist=abs(float(trigger)-float(s["price"]))
                            metrics_list.append({"dist":dist,"dist_pct":dist/max(abs(float(s["price"])),1e-12)*100, "trigger":trigger, "retrace":s.get("retrace")})
                    if metrics_list:
                        min_dist_pct = min(m["dist_pct"] for m in metrics_list)
                        min_dist = min(m["dist"] for m in metrics_list)
                    else:
                        min_dist_pct = None
                        min_dist = None
                    hits += 1
                    msg = f"\nPRE: {sym} | tf={tf} | signals={len(pre_signals)}"
                    print(msg)
                    if status_cb:
                        status_cb(msg)
                    results.append(
                        {
                            "symbol": sym,
                            "timeframe": tf,
                            "days": days,
                            "signal_count": len(pre_signals),
                            "signal_type": "PRE",
                            "min_dist_pct": min_dist_pct,
                            "min_dist": min_dist,
                            "signal_times": [
                                s["ts"].strftime("%Y-%m-%d %H:%M:%S") for s in pre_signals
                            ],
                            "signals": [
                                {
                                    "ts": s["ts"],
                                    "side": s["side"],
                                    "price": s["price"],
                                    "metrics": {"trigger":s.get("trigger"), "retrace":s.get("retrace"), "state":s.get("state"), "next_wave":s.get("next_wave")},
                                }
                                for s in pre_signals
                            ],
                        }
                    )
                    if hit_cb:
                        hit_cb(results[-1])
                    if _tg_notify:
                        _tg_notify("Elliott LIVE", sym, tf, "CONFIRMED", f"signals={len(live_signals)}")
                    if _tg_notify:
                        _tg_notify("Elliott PRE", sym, tf, "ONE-CANDLE-EARLY", f"signals={len(pre_signals)}")
                else:
                    if plot_hits:
                        df = compute_indicators(df)
                    impulses = detect_elliott_impulses(
                        df,
                        min_move=None,
                        retrace2_min=0.50,
                        retrace2_max=0.618,
                        retrace4_min=0.236,
                        retrace4_max=0.50,
                        wave3_ratio_min=1.272,
                        wave5_ratio_min=0.618,
                    )
                    impulses_all = detect_elliott_impulses_loose(df)
                    source_impulses = impulses if impulses else impulses_all
                    if not source_impulses:
                        continue
                    signals = build_wave3_signals(df, source_impulses)
                    live_signals = filter_live_signals(df, signals, lookback_bars=lookback_bars)
                    if not live_signals:
                        continue
                    live_impulses = [s["impulse"] for s in live_signals]
                    hits += 1
                    msg = f"\nLIVE: {sym} | tf={tf} | signals={len(live_signals)}"
                    print(msg)
                    if status_cb:
                        status_cb(msg)
                    results.append(
                        {
                            "symbol": sym,
                            "timeframe": tf,
                            "days": days,
                            "signal_count": len(live_signals),
                            "signal_type": "LIVE",
                            "signal_times": [
                                s["ts"].strftime("%Y-%m-%d %H:%M:%S") for s in live_signals
                            ],
                            "signals": [
                                {"ts": s["ts"], "side": s["side"], "price": s["price"]}
                                for s in live_signals
                            ],
                        }
                    )
                    if hit_cb:
                        hit_cb(results[-1])
                    if plot_hits:
                        plot_elliott_signals(
                            df,
                            sym,
                            tf,
                            live_impulses,
                            days=days,
                            title_suffix="LIVE",
                            show_all_waves=False,
                            impulses_all=None,
                        )
            except Exception as exc:
                if verbose:
                    print(f"Error for {sym} {tf}: {exc}")
            finally:
                if progress_cb:
                    progress_cb(checked, total)
        if stopped:
            break

    print(f"\nScan complete. Checked {checked} pairs. Live hits: {hits}.")
    if status_cb:
        status_cb(f"\nScan complete. Checked {checked} pairs. Live hits: {hits}.")
    if stopped:
        print("Scan stopped by user.")
        if status_cb:
            status_cb("Scan stopped by user.")
    if return_hits:
        return {
            "results": results,
            "stopped": stopped,
            "checked": checked,
            "total": total,
        }


def annotate_elliott_impulses(ax, impulses):
    if ax is None or not impulses:
        return
    for imp in impulses:
        color = "#00c087" if imp["side"] == "LONG" else "#f6465d"
        for wave_num, idx, price in imp["waves"]:
            ax.text(
                idx,
                price,
                str(wave_num),
                color=color,
                fontsize=9,
                fontweight="bold",
                ha="center",
                va="center",
                bbox=dict(boxstyle="round,pad=0.15", facecolor="#000000", edgecolor="#333333"),
            )


def annotate_pre_signals(ax, signals):
    if ax is None or not signals:
        return
    for s in signals:
        color = "#00bcd4" if s["side"] == "LONG" else "#ffb74d"
        label = "PRE L" if s["side"] == "LONG" else "PRE S"
        try:
            idx = ax.get_xaxis().convert_units(s["ts"])
        except Exception:
            idx = s.get("idx", None)
        if idx is None:
            try:
                idx = s["idx"]
            except Exception:
                continue
        ax.text(
            idx,
            s["price"],
            label,
            color=color,
            fontsize=8,
            fontweight="bold",
            ha="center",
            va="bottom",
            bbox=dict(boxstyle="round,pad=0.2", facecolor="#000000", edgecolor="#333333"),
        )


def _pre_signal_details(df, s, timeframe):
    p0 = s.get("pivot0")
    p1 = s.get("pivot1")
    if not p0 or not p1:
        return None
    idx0, price0, _ = p0
    idx1, price1, _ = p1
    side = s["side"]
    w1 = price1 - price0 if side == "LONG" else price0 - price1
    if w1 <= 0:
        return []

    if side == "LONG":
        zone_hi = price1 - w1 * 0.50
        zone_lo = price1 - w1 * 0.618
    else:
        zone_lo = price1 + w1 * 0.50
        zone_hi = price1 + w1 * 0.618

    current = df.iloc[-1]["close"]
    if current < zone_lo:
        status = "BELOW zone"
        dist = zone_lo - current
    elif current > zone_hi:
        status = "ABOVE zone"
        dist = current - zone_hi
    else:
        status = "INSIDE zone"
        dist = 0.0

    pct = (dist / current * 100) if current else 0.0

    try:
        tf_min = _timeframe_minutes(timeframe)
    except Exception:
        tf_min = 0
    try:
        idx_sig = df.index.get_loc(s["ts"])
        bars_ago = (len(df) - 1) - idx_sig
    except Exception:
        bars_ago = 0
    mins_ago = bars_ago * tf_min

    avg_move = df["close"].diff().abs().rolling(14).mean().iloc[-1]
    est_bars = (dist / avg_move) if avg_move and dist > 0 else 0.0

    if mins_ago:
        ago_text = f"{bars_ago} bars ago (~{mins_ago}m)"
    else:
        ago_text = f"{bars_ago} bars ago"

    return {
        "side": side,
        "ts": s["ts"],
        "price0": price0,
        "price1": price1,
        "w1": w1,
        "zone_lo": zone_lo,
        "zone_hi": zone_hi,
        "current": current,
        "dist": dist,
        "dist_pct": pct,
        "status": status,
        "bars_ago": bars_ago,
        "mins_ago": mins_ago,
        "ago_text": ago_text,
        "est_bars": est_bars,
    }


def draw_pre_info_box(ax, df, signals, timeframe):
    if ax is None or not signals:
        return
    # pick the most recent signal
    s = max(signals, key=lambda x: x["ts"])
    info = _pre_signal_details(df, s, timeframe)
    if not info:
        return

    dist_pct = info["dist_pct"]
    est_bars = info["est_bars"]
    if est_bars and est_bars > 0:
        est_text = f"~{est_bars:.1f} bars"
    else:
        est_text = "inside zone"

    summary = f"To confirm: {dist_pct:.2f}% | {est_text}"
    ax.text(
        0.99,
        0.97,
        summary,
        transform=ax.transAxes,
        ha="right",
        va="top",
        color="#ffd400",
        fontsize=11,
        family="monospace",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#000000", edgecolor="#333333"),
    )

    lines = [
        f"PRE {info['side']} @ {info['ts']:%m-%d %H:%M} | {info['ago_text']}",
        f"Wave1: {info['price0']:.6f} -> {info['price1']:.6f} (size {info['w1']:.6f})",
        f"W2 confirm zone (50-61.8%): {info['zone_lo']:.6f} - {info['zone_hi']:.6f}",
        f"Now: {info['current']:.6f} | to zone: {info['dist']:.6f} ({dist_pct:.2f}%) | {info['status']}",
        "Blue = PRE LONG | Orange = PRE SHORT",
    ]
    ax.text(
        0.99,
        0.89,
        "\n".join(lines),
        transform=ax.transAxes,
        ha="right",
        va="top",
        color="#cccccc",
        fontsize=8,
        family="monospace",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#000000", edgecolor="#333333"),
    )


def run_analysis(symbol, days=1, no_chart=False, verbose=False):
    df = fetch_last_days(symbol, days=days, extra_days=2, verbose=verbose)
    if df.empty:
        print("No data returned.")
        return

    df = compute_indicators(df)

    thresholds = [0.005, 0.02]  # 0.5% and 2%
    for t in thresholds:
        stars, events, cross_times = analyze_cross_success(df, min_move=t)

        total = len(cross_times)
        success = sum(1 for e in events if e["success"])
        rate = (success / total * 100) if total else 0

        print(f"\n=== Threshold: {t*100:.1f}% (last {days} day(s)) ===")
        print(f"Successful crosses (move before next cross): {success}")
        print(f"Total crosses (last {days} day(s)): {total}")
        print(f"Success rate: {rate:.1f}%")

        summarize_conditions(df, events, top_n=5)

        if not no_chart:
            fig, axes = mpf.plot(
                df,
                type="candle",
                style=build_style(),
                addplot=build_addplots(df, stars=stars),
                title=f"{symbol} 1m - Cross Success ({days} day(s), {t*100:.1f}%)",
                volume=True,
                mav=(),
                warn_too_much_data=50000,
                returnfig=True,
                figsize=(14, 8),
            )
            draw_overlay(axes[0], df.iloc[-1])
            draw_stats(axes[0], success, total)
            plt.show()


def run_cluster_analysis(symbol, days=1, no_chart=False, verbose=False):
    df = fetch_last_days(symbol, days=days, extra_days=1, verbose=verbose)
    if df.empty:
        print("No data returned.")
        return

    df = compute_indicators(df)
    signals = detect_cluster_signals(df, threshold=0.001)
    trades, open_pos = build_trades_from_signals(signals)
    entry_long_l1, entry_short_l1, entry_long_l2, entry_short_l2 = build_signal_markers(df, signals)
    _, _, _, _, exit_marks = build_trade_markers(df, trades)
    signal_moves = compute_signal_moves(signals, df)
    last_price = df.iloc[-1]["close"] if not df.empty else None
    closed_pct, open_pct, total_pct = compute_trade_summary(trades, open_pos, last_price)

    signals_l1 = sum(1 for s in signals if s["level"] == "L1")
    signals_l2 = sum(1 for s in signals if s["level"] == "L2")
    wins = sum(1 for t in trades if t["pnl_pct"] > 0)
    win_rate = (wins / len(trades) * 100) if trades else 0

    print(f"\nCluster signals (last {days} day(s)):")
    print(f"- signals: {len(signals)}")
    print(f"- signals L1: {signals_l1} | L2: {signals_l2}")
    print(f"- trades closed: {len(trades)}")
    if trades:
        print(f"- win rate: {win_rate:.1f}%")
    if open_pos:
        print(f"- open: {open_pos['side']} from {open_pos['entry_time']} @ {open_pos['entry_price']:.2f}")
    print(f"- net closed P/L: {closed_pct:.2f}%")
    if open_pct is not None:
        print(f"- open P/L: {open_pct:+.2f}%")
        print(f"- total P/L (closed + open): {total_pct:+.2f}%")

    if not no_chart:
        fig, axes = mpf.plot(
            df,
            type="candle",
            style=build_style(),
            addplot=build_addplots(
                df,
                entry_long_l1=entry_long_l1,
                entry_short_l1=entry_short_l1,
                entry_long_l2=entry_long_l2,
                entry_short_l2=entry_short_l2,
                exit_marks=exit_marks,
            ),
            title=f"{symbol} 1m - Cluster Signals ({days} day(s))",
            volume=True,
            mav=(),
            warn_too_much_data=50000,
            returnfig=True,
            figsize=(14, 8),
            panel_ratios=(2, 1),
        )
        draw_overlay(axes[0], df.iloc[-1])
        axv = axes[-1] if len(axes) > 1 else None
        if axv is None:
            print("Warning: volume panel not available; trade list hidden.")
        else:
            draw_trade_list(axv, trades, max_lines=10)
        draw_signal_list(axv, signal_moves, max_lines=10)
        summary_text = (
            f"Signals: {len(signals)} (L1 {signals_l1} / L2 {signals_l2}) | "
            f"Trades: {len(trades)} | Win: {win_rate:.1f}%\n"
            f"Net P/L: {total_pct:+.2f}% (closed {closed_pct:+.2f}%, open {open_pct:+.2f}% )"
            if open_pct is not None
            else f"Signals: {len(signals)} (L1 {signals_l1} / L2 {signals_l2}) | "
                 f"Trades: {len(trades)} | Win: {win_rate:.1f}%\n"
                 f"Net P/L: {closed_pct:+.2f}%"
        )
        draw_summary_box(axes[0], summary_text)
        plt.show()


def run_white_ma_analysis(symbol, days=2, no_chart=False, verbose=False):
    df = fetch_last_days(symbol, days=days, extra_days=2, verbose=verbose)
    if df.empty:
        print("No data returned.")
        return

    df = compute_indicators(df)
    trades, open_pos = detect_white_ma_strategy(
        df,
        min_body_ratio=0.7,
        min_penetration=0.5,
        tp_pct=0.005,
    )

    entry_short, entry_long, exit_tp, exit_sl = build_white_markers(df, trades, open_pos)
    last_price = df.iloc[-1]["close"] if not df.empty else None
    closed_pct, open_pct, total_pct = compute_trade_summary(trades, open_pos, last_price)

    wins = sum(1 for t in trades if t.get("reason") == "TP")
    win_rate = (wins / len(trades) * 100) if trades else 0

    print(f"\nWhite MA strategy (last {days} day(s)):")
    print(f"- trades closed: {len(trades)}")
    if trades:
        print(f"- win rate: {win_rate:.1f}%")
    if open_pos:
        print(
            f"- open: {open_pos['side']} from {open_pos['entry_time']} @ {open_pos['entry_price']:.2f}"
        )
    print(f"- net closed P/L: {closed_pct:.2f}%")
    if open_pct is not None:
        print(f"- open P/L: {open_pct:+.2f}%")
        print(f"- total P/L (closed + open): {total_pct:+.2f}%")

    if trades:
        print("\nTrades (copy one line at a time):")
        for i, t in enumerate(trades, 1):
            e_ts = t["entry_time"].strftime("%Y-%m-%d %H:%M")
            x_ts = t["exit_time"].strftime("%Y-%m-%d %H:%M")
            print(
                f"{i}. {t['side']} {e_ts} @{t['entry_price']:.4f} -> "
                f"{x_ts} @{t['exit_price']:.4f} | {t['pnl_pct']:+.2f}% | {t.get('reason','')}"
            )
        show_trades_window(trades, title=f"White MA Trades - {symbol}")

    if not no_chart:
        fig, axes = mpf.plot(
            df,
            type="candle",
            style=build_style(),
            addplot=build_addplots(
                df,
            ),
            title=f"{symbol} 1m - White MA Strategy ({days} day(s))",
            volume=True,
            mav=(),
            warn_too_much_data=50000,
            returnfig=True,
            figsize=(14, 8),
        )
        draw_overlay(axes[0], df.iloc[-1])
        # Shrink main axes to make room for side list
        left = 0.06
        gap = 0.02
        list_width = 0.22
        right_margin = 0.02
        main_width = max(0.55, 1.0 - left - gap - list_width - right_margin)
        for ax in axes:
            pos = ax.get_position()
            ax.set_position([left, pos.y0, main_width, pos.height])
        # Base markers (all trades)
        base_entry_short = _scatter_from_series(axes[0], df, entry_short, marker="v", color="#f6465d", size=90)
        base_entry_long = _scatter_from_series(axes[0], df, entry_long, marker="^", color="#00c087", size=90)
        base_tp = _scatter_from_series(axes[0], df, exit_tp, marker="^", color="#00c087", size=90)
        base_sl = _scatter_from_series(axes[0], df, exit_sl, marker="x", color="#ffffff", size=80)

        # Side list box
        ax_list = fig.add_axes([left + main_width + gap, 0.10, list_width, 0.80])
        try:
            attach_trade_list_interaction(
                fig,
                axes[0],
                ax_list,
                df,
                trades,
                open_pos,
                base_scatters=[base_entry_short, base_entry_long, base_tp, base_sl],
            )
        except Exception as exc:
            print(f"Warning: list interaction disabled due to error: {exc}")
        summary_text = (
            f"Trades: {len(trades)} | Win: {win_rate:.1f}%\n"
            f"Net P/L: {total_pct:+.2f}% (closed {closed_pct:+.2f}%, open {open_pct:+.2f}% )"
            if open_pct is not None
            else f"Trades: {len(trades)} | Win: {win_rate:.1f}%\n"
                 f"Net P/L: {closed_pct:+.2f}%"
        )
        draw_summary_box(axes[0], summary_text)
        plt.show()


def run_elliott_analysis(
    symbol,
    days=30,
    timeframe="1h",
    min_move=None,
    no_chart=False,
    verbose=False,
    signal_times=None,
    live_bars=0,
):
    df = fetch_last_days_tf(symbol, days=days, timeframe=timeframe, extra_days=2, verbose=verbose)
    if df.empty:
        print("No data returned.")
        return

    df = compute_indicators(df)
    pivots = _fractal_pivots(df, window=3)
    impulses = detect_elliott_impulses(
        df,
        min_move=None,
        retrace2_min=0.50,
        retrace2_max=0.618,
        retrace4_min=0.236,
        retrace4_max=0.50,
        wave3_ratio_min=1.272,
        wave5_ratio_min=0.618,
    )
    impulses_all = detect_elliott_impulses_loose(df)

    source_impulses = impulses if impulses else impulses_all
    if signal_times:
        source_impulses = filter_impulses_by_wave2_times(df, source_impulses, signal_times)
        if not source_impulses:
            print("No matching Elliott signals for provided times.")
            return
    if live_bars and live_bars > 0:
        source_impulses = filter_impulses_recent(df, source_impulses, lookback_bars=live_bars)
        if not source_impulses:
            print(f"No Elliott signals in last {live_bars} bars.")
            return
    wave3_signals = []
    for imp in source_impulses:
        side = imp["side"]
        # wave3 start is pivot of wave2 (index 2 in list)
        w2 = imp["waves"][1]
        wave3_signals.append(
            {
                "side": side,
                "ts": df.index[w2[1]],
                "price": w2[2],
                "metrics": imp.get("metrics"),
            }
        )

    ell_long = pd.Series(index=df.index, dtype=float)
    ell_short = pd.Series(index=df.index, dtype=float)
    for s in wave3_signals:
        if s["side"] == "LONG":
            ell_long.loc[s["ts"]] = s["price"]
        else:
            ell_short.loc[s["ts"]] = s["price"]

    print(f"\nElliott Impulses (Waves 1-5) | tf={timeframe} | last {days} day(s)")
    print("- min_move ignored (fractal pivots)")
    print(f"- pivots (fractal): {len(pivots)}")
    print(f"- loose impulses: {len(impulses_all)}")
    print(f"- impulses (strict): {len(impulses)}")
    if not impulses:
        print("- no strict impulses; showing signals from loose impulses")
    if wave3_signals:
        print("Wave 3 start signals:")
        for i, s in enumerate(wave3_signals, 1):
            m = s["metrics"]
            if m:
                print(
                    f"{i}. {s['side']} {s['ts']} @ {s['price']:.4f} | "
                    f"retr2 {m['retr2']*100:.1f}% | retr4 {m['retr4']*100:.1f}% | "
                    f"ext3 {m['ext3']:.2f}x | ext5 {m['ext5']:.2f}x"
                )
            else:
                print(f"{i}. {s['side']} {s['ts']} @ {s['price']:.4f} | loose")

    if not no_chart:
        # Main chart (signals) - same layout style as White MA
        fig, axes = mpf.plot(
            df,
            type="candle",
            style=build_style(),
            addplot=build_addplots(
                df,
                elliott_long=ell_long,
                elliott_short=ell_short,
            ),
            title=f"{symbol} {timeframe} - Elliott Waves 1-5 ({days} day(s))",
            volume=True,
            mav=(),
            warn_too_much_data=50000,
            returnfig=True,
            figsize=(14, 8),
        )
        draw_overlay(axes[0], df.iloc[-1])
        annotate_elliott_impulses(axes[0], source_impulses)

        # Build list data similar to White MA (using impulses)
        impulse_trades = []
        for imp in source_impulses:
            waves = imp.get("waves", [])
            if len(waves) < 5:
                continue
            w1, w2, w3, w4, w5 = waves
            entry_idx = w2[1]
            exit_idx = w5[1]
            entry_price = w2[2]
            exit_price = w5[2]
            tp1_idx = w3[1]
            tp1_price = w3[2]
            tp2_idx = w5[1]
            tp2_price = w5[2]
            stop_idx = imp["start_idx"]
            stop_price = imp["start_price"]
            side = imp["side"]
            if side == "LONG":
                pnl_pct = (exit_price / entry_price - 1) * 100
            else:
                pnl_pct = (entry_price / exit_price - 1) * 100
            impulse_trades.append(
                {
                    "side": side,
                    "entry_time": df.index[entry_idx],
                    "entry_price": entry_price,
                    "exit_time": df.index[exit_idx],
                    "exit_price": exit_price,
                    "pnl_pct": pnl_pct,
                    "reason": "IMPULSE" if impulses else "LOOSE",
                    "exit_kind": "TP2",
                    "tp1_time": df.index[tp1_idx],
                    "tp1_price": tp1_price,
                    "tp2_time": df.index[tp2_idx],
                    "tp2_price": tp2_price,
                    "stop_time": df.index[stop_idx],
                    "stop_price": stop_price,
                }
            )

        # Side list (like White MA)
        left = 0.06
        gap = 0.02
        list_width = 0.22
        right_margin = 0.02
        main_width = max(0.55, 1.0 - left - gap - list_width - right_margin)
        for ax in axes:
            pos = ax.get_position()
            ax.set_position([left, pos.y0, main_width, pos.height])

        ax_list = fig.add_axes([left + main_width + gap, 0.10, list_width, 0.80])
        try:
            attach_trade_list_interaction(
                fig,
                axes[0],
                ax_list,
                df,
                impulse_trades,
                open_pos=None,
                base_scatters=None,
            )
        except Exception as exc:
            print(f"Warning: list interaction disabled due to error: {exc}")

        summary_text = (
            f"Impulses: {len(impulses)} | Wave3 signals: {len(wave3_signals)}"
        )
        draw_summary_box(axes[0], summary_text)
        plt.show()

        # Separate page: all waves (loose) regardless of signal
        fig2, axes2 = mpf.plot(
            df,
            type="candle",
            style=build_style(),
            addplot=build_addplots(df),
            title=f"{symbol} {timeframe} - Elliott All Waves (loose)",
            volume=True,
            mav=(),
            warn_too_much_data=50000,
            returnfig=True,
            figsize=(14, 8),
        )
        draw_overlay(axes2[0], df.iloc[-1])
        annotate_elliott_impulses(axes2[0], impulses_all)
        plt.show()


def run_elliott_pre_analysis(symbol, days=3, timeframe="1h", live_bars=1, no_chart=False, verbose=False):
    """Single predictive Elliott workflow; uses no future candles."""
    df=fetch_last_days_tf(symbol,days=days,timeframe=timeframe,extra_days=1,verbose=verbose)
    if df.empty: print("No data returned."); return
    df=compute_indicators(df); signals=detect_elliott_next_wave_alerts(df,lookback_bars=live_bars)
    if not signals: print(f"No Early Next-Wave setup in last {live_bars} bars."); return
    pre_long=pd.Series(index=df.index,dtype=float); pre_short=pd.Series(index=df.index,dtype=float)
    for sig in signals: (pre_long if sig["side"]=="LONG" else pre_short).loc[sig["ts"]]=sig["price"]
    if no_chart: return signals
    fig,axes=mpf.plot(df,type="candle",style=build_style(),addplot=build_addplots(df,elliott_pre_long=pre_long,elliott_pre_short=pre_short),title=f"{symbol} {timeframe} - Elliott Early Next Wave ({days} day(s))",volume=True,mav=(),warn_too_much_data=50000,returnfig=True,figsize=(14,8))
    ax=axes[0]; draw_overlay(ax,df.iloc[-1]); annotate_pre_signals(ax,signals)
    impulses_all=detect_elliott_impulses_loose(df)
    if impulses_all: annotate_elliott_impulses(ax,impulses_all[-3:])
    sig=max(signals,key=lambda x:x["ts"]); piv=sig.get("pivots",())
    if len(piv)==3:
        xs=[x[0] for x in piv]; ys=[x[1] for x in piv]; ax.plot(xs,ys,color="#ffd400",linewidth=1.8,marker="o")
        for n,(x,y,_t) in enumerate(piv,1): ax.text(x,y,f"W{n}",color="#ffd400",fontweight="bold")
        end=sig["idx"]; trigger=sig["trigger"]; atr=float((df["high"]-df["low"]).rolling(14).mean().iloc[-1]); target=trigger+(atr*2 if sig["side"]=="LONG" else -atr*2)
        ax.plot([end,end+1,end+4],[sig["price"],trigger,target],linestyle="--",linewidth=2,color="#00ffff"); ax.text(end+1,trigger,f"NEXT {sig.get('next_wave','?')} trigger",color="#00ffff",fontweight="bold")
    plt.show(); return signals


def _parse_timeframes_arg(value):
    if not value:
        return None
    raw = value.strip()
    if not raw:
        return None
    if raw.lower() in ("all", "*"):
        return ["1m", "5m", "15m", "30m", "1h", "4h", "1d"]
    return [p.strip() for p in raw.split(",") if p.strip()]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--symbol", help="Symbol like BTC/USDT")
    parser.add_argument("--once", action="store_true", help="Run one update and exit")
    parser.add_argument("--analyze", action="store_true", help="Analyze cross outcomes")
    parser.add_argument("--cluster", action="store_true", help="Analyze cluster signal outcomes")
    parser.add_argument("--white", action="store_true", help="Analyze white MA strategy outcomes")
    parser.add_argument("--elliott", action="store_true", help="Analyze Elliott Wave 3 signals")
    parser.add_argument("--elliott-pre", action="store_true", help="Analyze Elliott PRE-ALERT signals")
    parser.add_argument("--elliott-scan-futures", action="store_true", help="Scan all MEXC futures for LIVE Elliott signals")
    parser.add_argument("--scan-timeframes", type=str, help="Comma-separated timeframes for futures scan (or 'all')")
    parser.add_argument("--signal-times", type=str, help="Comma-separated signal times for Elliott filtering")
    parser.add_argument("--live-bars", type=int, default=0, help="Show only signals within last N bars")
    parser.add_argument("--no-chart", action="store_true", help="Skip chart in analyze")
    parser.add_argument("--verbose", action="store_true", help="Verbose data fetch")
    parser.add_argument("--days", type=int, default=1, help="Days to analyze")
    parser.add_argument("--timeframe", type=str, default="1h", help="Timeframe (e.g. 1m, 1h)")
    parser.add_argument("--min-move", type=float, default=0.01, help="Min move for pivots (e.g. 0.01 = 0.01 fraction)")
    args = parser.parse_args()

    if args.elliott_scan_futures:
        tfs = _parse_timeframes_arg(args.scan_timeframes)
        scan_elliott_futures_live(
            timeframes=tfs,
            lookback_bars=3,
            verbose=args.verbose,
            plot_hits=True,
            return_hits=False,
        )
        return

    symbol = args.symbol
    if not symbol:
        try:
            symbol = input("Symbol (e.g. SILVERUSDT.P): ").strip()
        except EOFError:
            symbol = ""

    if not symbol:
        symbol = "SILVERUSDT.P"

    symbol = choose_symbol(symbol)
    if not symbol:
        sys.exit(1)

    if args.analyze:
        run_analysis(symbol, days=args.days, no_chart=args.no_chart, verbose=args.verbose)
        return

    if args.cluster:
        run_cluster_analysis(symbol, days=args.days, no_chart=args.no_chart, verbose=args.verbose)
        return

    if args.white:
        run_white_ma_analysis(symbol, days=args.days, no_chart=args.no_chart, verbose=args.verbose)
        return

    if args.elliott:
        signal_times = _parse_signal_times_arg(args.signal_times)
        run_elliott_analysis(
            symbol,
            days=args.days,
            timeframe=args.timeframe,
            min_move=args.min_move,
            no_chart=args.no_chart,
            verbose=args.verbose,
            signal_times=signal_times,
            live_bars=args.live_bars,
        )
        return

    if args.elliott_pre:
        run_elliott_pre_analysis(
            symbol,
            days=args.days,
            timeframe=args.timeframe,
            live_bars=args.live_bars or 1,
            no_chart=args.no_chart,
            verbose=args.verbose,
        )
        return

    plot_moving_avgs(symbol, show=True, live=not args.once)


if __name__ == "__main__":
    main()
