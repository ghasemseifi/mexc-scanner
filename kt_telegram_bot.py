#!/usr/bin/env python3
"""Headless MEXC scanner with a Telegram front end (no tkinter, no display).

Scans (each can be switched on/off from Telegram):
  kt     Kijun/Tenkan parallel near the Ichimoku cloud   (default 30m + 1h)
  stoch  Stoch RSI "zero": %K <= 1 on the closed candle  (default 30m)
  /three 3-line full-body scan, run on demand

After every 30-minute candle close every enabled scan runs over all MEXC
USDT-M futures and each NEW match is sent to Telegram with a chart image.
The phone only needs the Telegram app.

Quick start:
    cp .env.example .env        # fill TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID
    pip install -r requirements-server.txt
    python kt_telegram_bot.py

Other modes:
    python kt_telegram_bot.py --once        # one scan now, send ALL current matches, exit
    python kt_telegram_bot.py --scan-new    # one scan, send only NEW matches, exit (GitHub Actions)
    python kt_telegram_bot.py --dry-run     # scan and print only, no Telegram
    python kt_telegram_bot.py --test-telegram

Telegram commands (only the chat ids in TELEGRAM_CHAT_ID are served):
    /scan [kt|stoch|all]  /three [tf]  /status  /settings  /pause  /resume  /help
    /stoch 30m,1h|off     Stoch RSI zero scan timeframes (or disable)
    /kmax 1               max Stoch RSI K (0 - 1)
    /kt on|off            Kijun/Tenkan scan on/off
    /gap 0.3            max Kijun/Tenkan gap in percent (0.1 - 0.5)
    /spans A|B|AB       which cloud spans to measure the distance from
    /models price|candle|both
    /tf 30m,1h          Kijun/Tenkan timeframes
    /markets crypto,stocks,commodities
    /reset              forget already-sent signals
"""
import os

os.environ.setdefault("MPLBACKEND", "Agg")  # headless matplotlib - must precede the import

import argparse
import html
import io
import json
import logging
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import requests

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
SETTINGS_PATH = os.path.join(BASE_DIR, "kt_bot_settings.json")
STATE_PATH = os.path.join(BASE_DIR, "kt_bot_state.json")

log = logging.getLogger("kt_bot")

DEFAULT_SETTINGS = {
    "gap_pct": 0.30,                 # 0.1 .. 0.5
    "use_price_distance": True,      # price model: <= 5 x average candle range
    "use_candle_distance": True,     # candle model: cloud reaches the line within 5 candles
    "use_span_a": True,
    "use_span_b": True,
    "jobs": ["kt", "stoch"],         # automatic scans: kt = Kijun/Tenkan, stoch = Stoch RSI zero
    "kt_timeframes": ["30m", "1h"],
    "stoch_timeframes": ["30m"],
    "stoch_k_max": 1.0,              # 0 .. 1
    "stoch_forming": False,          # include the still-forming candle
    "markets": ["Crypto", "Stocks", "Commodities"],
    "paused": False,
    "max_photos_per_scan": 30,       # the rest are sent as one text list
}

_settings_lock = threading.Lock()
_state_lock = threading.Lock()
_scan_lock = threading.Lock()


# --------------------------------------------------------------------------
# small persistence helpers
# --------------------------------------------------------------------------
def _read_json(path, default):
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return default


def _write_json(path, data):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    os.replace(tmp, path)


def load_settings():
    with _settings_lock:
        cfg = dict(DEFAULT_SETTINGS)
        saved = _read_json(SETTINGS_PATH, {}) or {}
        if "timeframes" in saved and "kt_timeframes" not in saved:   # old settings file
            saved["kt_timeframes"] = saved["timeframes"]
        cfg.update(saved)
    cfg["gap_pct"] = min(0.5, max(0.1, float(cfg["gap_pct"])))
    cfg["stoch_k_max"] = min(1.0, max(0.0, float(cfg["stoch_k_max"])))
    return cfg


def save_settings(cfg):
    with _settings_lock:
        _write_json(SETTINGS_PATH, cfg)


def load_active(job):
    """Keys (symbol|tf) that matched in the previous scan of this job."""
    with _state_lock:
        return set(_read_json(STATE_PATH, {}).get("active", {}).get(job, []))


def save_active(job, keys):
    with _state_lock:
        st = _read_json(STATE_PATH, {})
        st.setdefault("active", {})[job] = sorted(keys)
        _write_json(STATE_PATH, st)


def reset_sent():
    with _state_lock:
        _write_json(STATE_PATH, {"active": {}})


# --------------------------------------------------------------------------
# Telegram
# --------------------------------------------------------------------------
class Telegram:
    def __init__(self, token, chat_ids, dry_run=False):
        self.token = token
        self.chat_ids = [str(c) for c in chat_ids]
        self.dry_run = dry_run
        self.base = f"https://api.telegram.org/bot{token}"
        self.session = requests.Session()

    @property
    def enabled(self):
        return bool(self.token and self.chat_ids) and not self.dry_run

    def _post(self, method, data=None, files=None, timeout=30, retries=3):
        for attempt in range(retries):
            try:
                r = self.session.post(f"{self.base}/{method}", data=data, files=files, timeout=timeout)
                if r.status_code == 429:
                    wait = 5
                    try:
                        wait = int(r.json().get("parameters", {}).get("retry_after", 5))
                    except Exception:
                        pass
                    time.sleep(min(wait + 1, 60))
                    if files:  # file objects are consumed; callers re-open via bytes
                        for v in files.values():
                            try:
                                v[1].seek(0)
                            except Exception:
                                pass
                    continue
                if not r.ok:
                    log.warning("Telegram %s failed: %s %s", method, r.status_code, r.text[:200])
                return r
            except requests.RequestException as exc:
                log.warning("Telegram %s error (try %d): %s", method, attempt + 1, exc)
                time.sleep(2 * (attempt + 1))
        return None

    def send_text(self, text, chat_id=None, silent=False):
        targets = [str(chat_id)] if chat_id else self.chat_ids
        if self.dry_run:
            print(f"[dry-run text]\n{text}\n")
            return True
        ok = True
        for cid in targets:
            # Telegram limit is 4096 chars; split on line boundaries.
            chunks, cur = [], ""
            for line in text.split("\n"):
                if len(cur) + len(line) + 1 > 3900:
                    chunks.append(cur)
                    cur = ""
                cur += line + "\n"
            if cur.strip():
                chunks.append(cur)
            for ch in chunks:
                r = self._post("sendMessage", data={
                    "chat_id": cid, "text": ch, "parse_mode": "HTML",
                    "disable_web_page_preview": "true", "disable_notification": str(bool(silent)).lower(),
                })
                ok = ok and bool(r is not None and r.ok)
        return ok

    def send_photo(self, png_bytes, caption="", chat_id=None):
        targets = [str(chat_id)] if chat_id else self.chat_ids
        if self.dry_run:
            print(f"[dry-run photo {len(png_bytes)} bytes]\n{caption}\n")
            return True
        ok = True
        for cid in targets:
            buf = io.BytesIO(png_bytes)
            r = self._post("sendPhoto", data={"chat_id": cid, "caption": caption[:1024], "parse_mode": "HTML"},
                           files={"photo": ("chart.png", buf, "image/png")}, timeout=60)
            ok = ok and bool(r is not None and r.ok)
        return ok

    def get_updates(self, offset, timeout=25):
        try:
            r = self.session.get(f"{self.base}/getUpdates", params={
                "offset": offset, "timeout": timeout, "allowed_updates": json.dumps(["message"]),
            }, timeout=timeout + 10)
            if r.ok:
                return r.json().get("result", [])
            log.warning("getUpdates failed: %s %s", r.status_code, r.text[:200])
        except requests.RequestException as exc:
            log.warning("getUpdates error: %s", exc)
        time.sleep(5)
        return []


# --------------------------------------------------------------------------
# Chart rendering (pure matplotlib, so no GUI / mplfinance needed)
# --------------------------------------------------------------------------
def render_chart_png(df, ev, bars=110):
    import matplotlib
    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt
    import moving_avg

    closed = moving_avg._kt_drop_forming_bar(df, ev["timeframe"])
    ich = moving_avg._kt_ichimoku_frame(closed)
    n = len(ich)
    pos = ich.index.get_indexer([pd.Timestamp(ev["time"])], method="nearest")[0]
    start = max(0, pos - bars)
    end_bar = pos + 1

    # span arrays indexed by bar position, extended 26 bars into the future
    a_plot = np.concatenate([np.full(26, np.nan), ich["span_a_raw"].to_numpy(float)])
    b_plot = np.concatenate([np.full(26, np.nan), ich["span_b_raw"].to_numpy(float)])
    x_future = np.arange(start, n + 26)
    a, b = a_plot[start:n + 26], b_plot[start:n + 26]

    bg, fg, grid = "#0b0e14", "#d0d4dc", "#1c2230"
    up, dn = "#00c087", "#f6465d"
    fig, ax = plt.subplots(figsize=(11, 6), dpi=110)
    fig.patch.set_facecolor(bg)
    ax.set_facecolor(bg)

    xs = np.arange(start, end_bar)
    o = ich["open"].to_numpy(float)[start:end_bar]
    h = ich["high"].to_numpy(float)[start:end_bar]
    l = ich["low"].to_numpy(float)[start:end_bar]
    c = ich["close"].to_numpy(float)[start:end_bar]
    colors = np.where(c >= o, up, dn)
    ax.vlines(xs, l, h, colors=colors, linewidth=0.8, zorder=3)
    body_lo, body_hi = np.minimum(o, c), np.maximum(o, c)
    flat = (body_hi - body_lo) < 1e-12
    body_hi = np.where(flat, body_lo + (h - l) * 0.02 + 1e-12, body_hi)
    ax.bar(xs, body_hi - body_lo, bottom=body_lo, width=0.7, color=colors, zorder=4)

    ax.fill_between(x_future, a, b, where=(a >= b), color="#2ecc71", alpha=0.18, linewidth=0, zorder=1)
    ax.fill_between(x_future, a, b, where=(a < b), color="#e74c3c", alpha=0.18, linewidth=0, zorder=1)
    ax.plot(x_future, a, color="#2ecc71", linewidth=0.9, label="Span A", zorder=2)
    ax.plot(x_future, b, color="#e67e22", linewidth=0.9, label="Span B", zorder=2)
    ax.plot(xs, ich["tenkan"].to_numpy(float)[start:end_bar], color="#00bcd4", linewidth=1.5, label="Tenkan", zorder=5)
    ax.plot(xs, ich["kijun"].to_numpy(float)[start:end_bar], color="#ff5252", linewidth=1.5, label="Kijun", zorder=5)
    ax.axvline(pos, color="#ffd400", linewidth=0.8, linestyle=":", zorder=2)

    # y-range: focus on candles + lines, not on far-away cloud parts
    focus = np.concatenate([l, h, ich["tenkan"].to_numpy(float)[start:end_bar], ich["kijun"].to_numpy(float)[start:end_bar],
                            a[: end_bar - start + 12], b[: end_bar - start + 12]])
    focus = focus[np.isfinite(focus)]
    lo, hi = float(focus.min()), float(focus.max())
    pad = (hi - lo) * 0.06 or abs(hi) * 0.01
    ax.set_ylim(lo - pad, hi + pad)
    ax.set_xlim(start - 1, n + 26)

    # time labels on the real bars
    step = max(1, (end_bar - start) // 8)
    tick_pos = list(range(start, end_bar, step))
    ax.set_xticks(tick_pos)
    ax.set_xticklabels([f"{ich.index[p]:%m-%d %H:%M}" for p in tick_pos], rotation=0, fontsize=8, color=fg)
    ax.tick_params(axis="y", colors=fg, labelsize=8)
    ax.yaxis.tick_right()
    ax.grid(True, color=grid, linewidth=0.6)
    for sp in ax.spines.values():
        sp.set_color(grid)

    ax.set_title(f"{ev['symbol']}  |  {ev['timeframe']}  |  Kijun/Tenkan parallel  |  gap {ev['gap_pct']:.3f}%",
                 color=fg, fontsize=11, loc="left")
    leg = ax.legend(loc="upper left", fontsize=8, facecolor=bg, edgecolor=grid, labelcolor=fg, ncol=4)
    for t in leg.get_texts():
        t.set_color(fg)

    buf = io.BytesIO()
    fig.savefig(buf, format="png", facecolor=bg, bbox_inches="tight")
    plt.close(fig)
    return buf.getvalue()


# --------------------------------------------------------------------------
# Scanning
# --------------------------------------------------------------------------
_POSITION_TXT = {"above_cloud": "بالای ابر", "below_cloud": "زیر ابر", "inside_cloud": "داخل ابر"}
JOB_TITLES = {"kt": "کیجون/تنکان موازی", "stoch": "لگاریتم صفر (Stoch RSI)"}


def caption_for(ev):
    sym = html.escape(str(ev["symbol"]))
    when = f"{pd.Timestamp(ev['time']):%Y-%m-%d %H:%M} (Istanbul)"
    if ev.get("scan_mode") == "stoch_rsi_zero":
        d = f" | D {ev['d']:.2f}" if ev.get("d") is not None else ""
        rsi = f" | RSI {ev['rsi']:.1f}" if ev.get("rsi") is not None else ""
        live = "\n⚠️ کندل زنده (هنوز بسته نشده)" if ev.get("forming") else ""
        return (
            f"📉 <b>لگاریتم صفر (Stoch RSI)</b>\n"
            f"<b>{sym}</b> | تایم <b>{ev['timeframe']}</b>\n"
            f"K = <b>{ev['k']:.2f}</b>{d}{rsi}\n"
            f"قیمت بسته‌شدن: {ev['close']:.8g}\n"
            f"کندل: {when}{live}"
        )
    if ev.get("scan_mode") in ("kijun_tenkan_parallel", None) and "gap_pct" in ev:
        model = "قیمتی" if ev.get("best_model") == "price" else "کندلی"
        return (
            f"📡 <b>کیجون تنکان موازی</b>\n"
            f"<b>{sym}</b> | تایم <b>{ev['timeframe']}</b>\n"
            f"اختلاف کیجون/تنکان: {ev['gap_pct']:.3f}%\n"
            f"موقعیت: {_POSITION_TXT.get(ev.get('cloud_position'), 'نزدیک ابر')} | اسپن {ev.get('best_span')} "
            f"({model}: {ev.get('best_candles', 0):.1f} کندل)\n"
            f"کندل بسته‌شده: {when}\n"
            f"قیمت خط‌ها: {ev['level']:.8g}"
        )
    crossed = ", ".join(ev.get("crossed") or []) or "-"
    return (
        f"🔱 <b>اسکن ۳ خط</b> ({html.escape(str(ev.get('scan_mode', '')))})\n"
        f"<b>{sym}</b> | تایم <b>{ev.get('timeframe')}</b>\n"
        f"نوع: {html.escape(str(ev.get('type', '')))} | خطوط: {html.escape(crossed)}\n"
        f"کندل: {when}"
    )


def short_line(ev):
    sym = html.escape(str(ev["symbol"]))
    if ev.get("scan_mode") == "stoch_rsi_zero":
        return f"• {sym} | {ev['timeframe']} | K {ev['k']:.2f}"
    if "gap_pct" in ev:
        return (f"• {sym} | {ev['timeframe']} | gap {ev['gap_pct']:.3f}% | "
                f"{_POSITION_TXT.get(ev.get('cloud_position'), '')} | اسپن {ev.get('best_span')}")
    return f"• {sym} | {ev.get('timeframe')} | {html.escape(str(ev.get('type', '')))}"


def render_event_png(df, ev):
    """PNG chart for any event type."""
    if ev.get("scan_mode") == "stoch_rsi_zero":
        import moving_avg
        fig = moving_avg.plot_stoch_rsi_zero_event(df, ev, pad_bars=120, title_prefix=ev["symbol"])
        if fig is None:
            raise RuntimeError("no chart")
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=100, facecolor=fig.get_facecolor(), bbox_inches="tight")
        return buf.getvalue()
    if "gap_pct" in ev:
        return render_chart_png(df, ev)
    import moving_avg
    fig = moving_avg.plot_three_line_event(df, ev, pad_bars=40, title_prefix=f"{ev['symbol']} 3-Line")
    if fig is None:
        raise RuntimeError("no chart")
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=100, facecolor=fig.get_facecolor(), bbox_inches="tight")
    return buf.getvalue()


def select_symbols(cfg):
    import moving_avg
    symbols = moving_avg.get_swap_symbols_ranked("volume", True)
    wanted = {m.capitalize() for m in cfg["markets"]}
    if wanted != {"Crypto", "Stocks", "Commodities"}:
        symbols = [s for s in symbols if moving_avg.classify_swap_symbol(s) in wanted]
    return moving_avg.usdt_symbols_only(symbols)


def _scan_one(job, symbol, tf, cfg):
    import moving_avg
    try:
        limit = 400 if job == "stoch" else 300
        df = moving_avg.fetch_ohlcv(symbol, timeframe=tf, limit=limit)
        if df is None or df.empty:
            return None
        df = moving_avg._drop_future_live_bars(df, timeframe=tf, allowance_bars=1)
        if df is None or df.empty:
            return None
        if job == "stoch":
            ev = moving_avg.detect_stoch_rsi_zero(
                df, timeframe=tf, k_max=cfg["stoch_k_max"], use_forming_candle=bool(cfg["stoch_forming"]))
        else:
            ev = moving_avg.detect_kijun_tenkan_parallel(
                df, timeframe=tf, max_gap_pct=cfg["gap_pct"],
                use_price_distance=cfg["use_price_distance"], use_candle_distance=cfg["use_candle_distance"],
                use_span_a=cfg["use_span_a"], use_span_b=cfg["use_span_b"],
            )
        if not ev:
            return None
        ev["symbol"] = symbol
        return ev, df
    except Exception as exc:
        log.debug("scan error %s %s: %s", symbol, tf, exc)
        return None


def _job_timeframes(cfg, job):
    return list(cfg["stoch_timeframes"] if job == "stoch" else cfg["kt_timeframes"])


def _report(tg, cfg, job, fresh, n_symbols, dur, chat_id):
    """Send header + photos + text list for new events. Returns keys reported successfully."""
    tg.send_text(f"🔎 <b>{len(fresh)}</b> سیگنال جدید «{JOB_TITLES.get(job, job)}» "
                 f"(بررسی {n_symbols} نماد، {dur:.0f} ثانیه)", chat_id=chat_id)
    max_photos = int(cfg.get("max_photos_per_scan", 30))
    reported = []
    for idx, (ev, df) in enumerate(fresh):
        if idx >= max_photos:
            break
        try:
            ok = tg.send_photo(render_event_png(df, ev), caption_for(ev), chat_id=chat_id)
        except Exception as exc:
            log.warning("chart failed for %s: %s", ev["symbol"], exc)
            ok = tg.send_text(caption_for(ev), chat_id=chat_id)
        if ok:
            reported.append(ev["_key"])
        time.sleep(0.4)  # stay below Telegram's per-chat rate limit
    rest = fresh[max_photos:]
    if rest:
        lines = ["📋 بقیه‌ی سیگنال‌ها (بدون نمودار):"] + [short_line(ev) for ev, _ in rest]
        if tg.send_text("\n".join(lines), chat_id=chat_id):
            reported.extend(ev["_key"] for ev, _ in rest)
    return reported


def run_scan(tg, cfg, workers, only_new=True, chat_id=None, reason="auto", jobs=None):
    """Scan every enabled job once. Returns the list of events that were reported.

    only_new=True : report matches that were not matching in the previous scan of that job
                    (state kept in kt_bot_state.json) - used for automatic scans.
    only_new=False: report every current match - used for manual /scan.
    """
    if not _scan_lock.acquire(blocking=False):
        if chat_id:
            tg.send_text("⏳ یک اسکن در حال اجراست؛ بعد از پایانش نتیجه می‌آید.", chat_id=chat_id)
        return []
    try:
        jobs = list(jobs or cfg["jobs"])
        if not jobs:
            if chat_id:
                tg.send_text("هیچ اسکنی فعال نیست. /kt on یا /stoch 30m", chat_id=chat_id)
            return []
        try:
            symbols = select_symbols(cfg)
        except Exception as exc:
            log.error("cannot load symbols: %s", exc)
            tg.send_text(f"⚠️ دریافت لیست نمادهای MEXC ناموفق بود: {html.escape(str(exc))[:300]}", chat_id=chat_id)
            return []
        manual = reason != "auto"
        all_reported = []
        for job in jobs:
            t0 = time.time()
            tfs = _job_timeframes(cfg, job)
            work = [(s, tf) for s in symbols for tf in tfs]
            log.info("scan start [%s] (%s): %d symbols x %s", job, reason, len(symbols), tfs)
            hits = []
            with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
                for res in pool.map(lambda j: _scan_one(job, j[0], j[1], cfg), work):
                    if res:
                        hits.append(res)
            if job == "stoch":
                hits.sort(key=lambda r: (r[0]["k"], r[0]["symbol"]))
            else:
                hits.sort(key=lambda r: (r[0]["symbol"], r[0]["timeframe"]))
            prev = load_active(job) if only_new else set()
            fresh = []
            for ev, df in hits:
                ev["_key"] = f"{ev['symbol']}|{ev['timeframe']}"
                if ev["_key"] not in prev:
                    fresh.append((ev, df))
            dur = time.time() - t0
            log.info("scan done [%s] in %.0fs: %d matches, %d new", job, dur, len(hits), len(fresh))

            reported = []
            if fresh:
                reported = _report(tg, cfg, job, fresh, len(symbols), dur, chat_id)
                all_reported.extend(ev for ev, _ in fresh if ev["_key"] in reported)
            elif manual:
                tg.send_text(f"✅ «{JOB_TITLES.get(job, job)}»: اسکن کامل شد ({len(symbols)} نماد، {dur:.0f} ثانیه). "
                             f"{'سیگنال جدیدی نیست' if hits else 'موردی پیدا نشد'}.", chat_id=chat_id)
            if only_new and not tg.dry_run:
                # still-matching old ones stay "known"; new ones count once they were delivered
                current = {ev["_key"] for ev, _ in hits}
                save_active(job, (prev & current) | set(reported))
        return all_reported
    finally:
        _scan_lock.release()


def run_three_scan(tg, cfg, chat_id, tf="5m", mode="three_line_full_body", days=3, lookback=3):
    """On-demand 3-line scan (sequential, can take several minutes)."""
    if not _scan_lock.acquire(blocking=False):
        tg.send_text("⏳ یک اسکن در حال اجراست؛ بعد از پایانش دوباره بزن.", chat_id=chat_id)
        return
    try:
        import moving_avg
        t0 = time.time()
        try:
            symbols = select_symbols(cfg)
        except Exception as exc:
            return tg.send_text(f"⚠️ دریافت لیست نمادها ناموفق بود: {html.escape(str(exc))[:300]}", chat_id=chat_id)
        events, dfs = moving_avg.scan_three_line_full_body_symbols(
            symbols=symbols, timeframe=tf, days=days, lookback_bars=lookback, scan_mode=mode)
        dur = time.time() - t0
        if not events:
            return tg.send_text(f"✅ اسکن ۳ خط ({tf}) کامل شد ({len(symbols)} نماد، {dur:.0f} ثانیه). موردی پیدا نشد.",
                                chat_id=chat_id)
        pairs = []
        for ev in events:
            ev.setdefault("timeframe", tf)
            ev["_key"] = f"{ev['symbol']}|{tf}"
            pairs.append((ev, dfs.get(ev["symbol"])))
        pairs = [(e, d) for e, d in pairs if d is not None]
        _report(tg, cfg, "three", pairs, len(symbols), dur, chat_id)
    finally:
        _scan_lock.release()


def next_run_time(now=None, interval_min=30, delay_sec=25):
    """Next 30-minute candle close + a few seconds so the exchange has published the bar."""
    now = now or time.time()
    step = interval_min * 60
    return (int(now // step) + 1) * step + delay_sec


# --------------------------------------------------------------------------
# Command handling
# --------------------------------------------------------------------------
JOB_TITLES["three"] = "اسکن ۳ خط"
HELP_TEXT = (
    "🤖 <b>اسکنر MEXC</b>\n"
    "بعد از بسته‌شدن هر کندل ۳۰ دقیقه، اسکن‌های فعال روی همه‌ی فیوچرز MEXC اجرا می‌شود "
    "و فقط سیگنال‌های جدید با نمودار می‌آید.\n\n"
    "<b>اسکن</b>\n"
    "/scan – همه‌ی اسکن‌های فعال همین حالا (همه‌ی نتیجه‌ها)\n"
    "/scan kt یا /scan stoch – فقط یکی\n"
    "/three 5m – اسکن ۳ خط (کند است؛ چند دقیقه)\n\n"
    "<b>لگاریتم صفر (Stoch RSI)</b>\n"
    "/stoch 30m,1h – روشن کردن با این تایم‌ها؛ /stoch off خاموش\n"
    "/kmax 1 – حداکثر K (۰ تا ۱)\n\n"
    "<b>کیجون/تنکان موازی</b>\n"
    "/kt on یا /kt off\n"
    "/gap 0.3 – حداکثر اختلاف (۰.۱ تا ۰.۵ درصد)\n"
    "/spans A یا B یا AB – فاصله از کدام اسپن\n"
    "/models price یا candle یا both – مدل فاصله\n"
    "/tf 30m,1h – تایم‌فریم‌ها\n\n"
    "<b>عمومی</b>\n"
    "/markets crypto,stocks,commodities – بازارها\n"
    "/settings /status – وضعیت\n"
    "/pause و /resume – توقف و ادامه‌ی اسکن خودکار\n"
    "/reset – پاک‌کردن حافظه‌ی سیگنال‌ها"
)


def settings_text(cfg):
    spans = "+".join(s for s, on in (("A", cfg["use_span_a"]), ("B", cfg["use_span_b"])) if on) or "-"
    models = "+".join(m for m, on in (("قیمتی", cfg["use_price_distance"]), ("کندلی", cfg["use_candle_distance"])) if on) or "-"
    kt_on = "kt" in cfg["jobs"]
    st_on = "stoch" in cfg["jobs"]
    return (
        "⚙️ <b>تنظیمات</b>\n"
        f"<b>کیجون/تنکان</b>: {'فعال' if kt_on else 'خاموش'} | تایم: {', '.join(cfg['kt_timeframes'])}\n"
        f"  اختلاف ≤ {cfg['gap_pct']:.2f}% | اسپن: {spans} | مدل: {models}\n"
        f"<b>Stoch RSI</b>: {'فعال' if st_on else 'خاموش'} | تایم: {', '.join(cfg['stoch_timeframes'])} | K ≤ {cfg['stoch_k_max']:g}\n"
        f"بازارها: {', '.join(cfg['markets'])}\n"
        f"اسکن خودکار: {'متوقف' if cfg['paused'] else 'فعال'}"
    )


_ALLOWED_TFS = ("5m", "15m", "30m", "1h", "4h", "1d")


def _parse_tfs(arg):
    tfs = [t.strip().lower() for t in (arg or "").split(",") if t.strip()]
    return tfs if tfs and all(t in _ALLOWED_TFS for t in tfs) else None


def handle_command(tg, text, chat_id, ctx):
    parts = text.strip().split()
    if not parts or not parts[0].startswith("/"):
        return
    cmd = parts[0].split("@")[0].lower()
    args = parts[1:]
    cfg = load_settings()
    reply = lambda t: tg.send_text(t, chat_id=chat_id)

    def toggle_job(job, on):
        jobs = [j for j in cfg["jobs"] if j != job]
        if on:
            jobs.append(job)
        cfg["jobs"] = jobs

    if cmd in ("/start", "/help"):
        reply(HELP_TEXT)
    elif cmd == "/settings":
        reply(settings_text(cfg))
    elif cmd == "/status":
        nxt = time.strftime("%H:%M:%S", time.localtime(ctx["next_run"])) if ctx.get("next_run") else "-"
        reply(f"{settings_text(cfg)}\n\nاسکن بعدی: {nxt} (ساعت سرور)\nاسکن در حال اجرا: {'بله' if _scan_lock.locked() else 'خیر'}")
    elif cmd == "/scan":
        which = (args[0].lower() if args else "all")
        if which not in ("all", "kt", "stoch"):
            return reply("مثلاً: /scan یا /scan kt یا /scan stoch")
        jobs = None if which == "all" else [which]
        reply("🔎 اسکن شروع شد… (چند دقیقه طول می‌کشد)")
        threading.Thread(target=run_scan, args=(tg, cfg, ctx["workers"]),
                         kwargs={"only_new": False, "chat_id": chat_id, "reason": "manual", "jobs": jobs},
                         daemon=True).start()
    elif cmd == "/three":
        tf = (args[0].lower() if args else "5m")
        if tf not in _ALLOWED_TFS:
            return reply("مثلاً: /three 5m")
        reply(f"🔱 اسکن ۳ خط ({tf}) شروع شد؛ ممکن است ۱۰ دقیقه یا بیشتر طول بکشد.")
        threading.Thread(target=run_three_scan, args=(tg, cfg, chat_id), kwargs={"tf": tf}, daemon=True).start()
    elif cmd == "/pause":
        cfg["paused"] = True; save_settings(cfg); reply("⏸ اسکن خودکار متوقف شد.")
    elif cmd == "/resume":
        cfg["paused"] = False; save_settings(cfg); reply("▶️ اسکن خودکار فعال شد.")
    elif cmd == "/reset":
        reset_sent(); reply("🧹 حافظه‌ی سیگنال‌ها پاک شد؛ اسکن بعدی همه‌ی موارد فعلی را دوباره می‌فرستد.")
    elif cmd == "/kt":
        v = (args[0].lower() if args else "")
        if v not in ("on", "off"):
            return reply("مثلاً: /kt on یا /kt off")
        toggle_job("kt", v == "on"); save_settings(cfg); reply("✅ " + settings_text(cfg))
    elif cmd == "/stoch":
        v = (args[0].lower() if args else "")
        if v == "off":
            toggle_job("stoch", False)
        else:
            tfs = _parse_tfs(v)
            if not tfs:
                return reply("مثلاً: /stoch 30m یا /stoch 30m,1h یا /stoch off  (مقادیر مجاز: 5m,15m,30m,1h,4h,1d)")
            cfg["stoch_timeframes"] = tfs
            toggle_job("stoch", True)
        save_settings(cfg); reply("✅ " + settings_text(cfg))
    elif cmd == "/kmax":
        try:
            v = float(args[0].replace(",", "."))
            if not 0 <= v <= 1:
                raise ValueError
        except Exception:
            return reply("عدد بین 0 تا 1 بده؛ مثلاً: /kmax 1")
        cfg["stoch_k_max"] = v; save_settings(cfg); reply("✅ " + settings_text(cfg))
    elif cmd == "/gap":
        try:
            v = float(args[0].replace(",", "."))
            if not 0.1 <= v <= 0.5:
                raise ValueError
        except Exception:
            return reply("عدد بین 0.1 تا 0.5 بده؛ مثلاً: /gap 0.3")
        cfg["gap_pct"] = v; save_settings(cfg); reply(f"✅ حداکثر اختلاف: {v:.2f}%")
    elif cmd == "/spans":
        v = (args[0] if args else "").upper()
        if v not in ("A", "B", "AB", "BA"):
            return reply("مثلاً: /spans A یا /spans B یا /spans AB")
        cfg["use_span_a"], cfg["use_span_b"] = "A" in v, "B" in v
        save_settings(cfg); reply("✅ " + settings_text(cfg))
    elif cmd == "/models":
        v = (args[0] if args else "").lower()
        if v not in ("price", "candle", "both"):
            return reply("مثلاً: /models price یا /models candle یا /models both")
        cfg["use_price_distance"] = v in ("price", "both")
        cfg["use_candle_distance"] = v in ("candle", "both")
        save_settings(cfg); reply("✅ " + settings_text(cfg))
    elif cmd == "/tf":
        tfs = _parse_tfs(args[0] if args else "")
        if not tfs:
            return reply("مثلاً: /tf 30m,1h  (مقادیر مجاز: 5m,15m,30m,1h,4h,1d)")
        cfg["kt_timeframes"] = tfs; save_settings(cfg); reply("✅ " + settings_text(cfg))
    elif cmd == "/markets":
        names = {"crypto": "Crypto", "stocks": "Stocks", "commodities": "Commodities"}
        ms = [names.get(t.strip().lower()) for t in (args[0] if args else "").split(",") if t.strip()]
        if not ms or None in ms:
            return reply("مثلاً: /markets crypto,stocks,commodities")
        cfg["markets"] = ms; save_settings(cfg); reply("✅ " + settings_text(cfg))
    else:
        reply("دستور نامعتبر. /help")


def command_loop(tg, ctx, stop):
    offset = None
    allowed = set(tg.chat_ids)
    while not stop.is_set():
        for upd in tg.get_updates(offset):
            offset = upd["update_id"] + 1
            msg = upd.get("message") or {}
            cid = str((msg.get("chat") or {}).get("id", ""))
            text = msg.get("text") or ""
            if cid not in allowed:
                if text.startswith("/start"):
                    tg.send_text(f"⛔ این چت مجاز نیست. شناسه‌ی چت: <code>{html.escape(cid)}</code>", chat_id=cid)
                continue
            try:
                handle_command(tg, text, cid, ctx)
            except Exception as exc:
                log.exception("command failed")
                tg.send_text(f"⚠️ خطا: {html.escape(str(exc))[:200]}", chat_id=cid)


def scheduler_loop(tg, ctx, stop):
    ctx["next_run"] = next_run_time()
    while not stop.is_set():
        if time.time() >= ctx["next_run"]:
            ctx["next_run"] = next_run_time()
            cfg = load_settings()
            if not cfg["paused"]:
                try:
                    run_scan(tg, cfg, ctx["workers"])
                except Exception:
                    log.exception("scheduled scan failed")
        stop.wait(5)


# --------------------------------------------------------------------------
# main
# --------------------------------------------------------------------------
def main():
    try:
        from dotenv import load_dotenv
        load_dotenv(os.path.join(BASE_DIR, ".env"))
    except Exception:
        pass
    ap = argparse.ArgumentParser(description="MEXC scanner (Kijun/Tenkan, Stoch RSI zero, 3-line) -> Telegram")
    ap.add_argument("--once", action="store_true", help="scan once, report ALL current matches, exit")
    ap.add_argument("--scan-new", action="store_true",
                    help="scan once, report only NEW matches (state in kt_bot_state.json), exit; for schedulers")
    ap.add_argument("--jobs", help="override enabled scans for this run, e.g. kt,stoch")
    ap.add_argument("--kt-tf", help="override Kijun/Tenkan timeframes for this run, e.g. 30m,1h")
    ap.add_argument("--stoch-tf", help="override Stoch RSI timeframes for this run, e.g. 30m,1h")
    ap.add_argument("--kmax", type=float, help="override Stoch RSI max K for this run (0-1)")
    ap.add_argument("--dry-run", action="store_true", help="print instead of sending to Telegram")
    ap.add_argument("--test-telegram", action="store_true", help="send a test message and exit")
    ap.add_argument("--workers", type=int, default=int(os.getenv("KT_WORKERS", "4")),
                    help="parallel fetch threads (default 4; use 1 if MEXC rate-limits you)")
    ap.add_argument("--no-start-scan", action="store_true", help="do not scan right after start")
    args = ap.parse_args()

    logging.basicConfig(level=os.getenv("KT_LOG_LEVEL", "INFO"),
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    token = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
    chat_ids = [c.strip() for c in os.getenv("TELEGRAM_CHAT_ID", "").split(",") if c.strip()]
    if not args.dry_run and not (token and chat_ids):
        sys.exit("TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID must be set (see .env.example), or use --dry-run.")
    tg = Telegram(token, chat_ids, dry_run=args.dry_run)

    if args.test_telegram:
        ok = tg.send_text("✅ تست اتصال اسکنر MEXC موفق بود.")
        sys.exit(0 if ok else 1)

    cfg = load_settings()
    if args.jobs:
        cfg["jobs"] = [j.strip() for j in args.jobs.split(",") if j.strip() in ("kt", "stoch")]
    if args.kt_tf:
        cfg["kt_timeframes"] = _parse_tfs(args.kt_tf) or cfg["kt_timeframes"]
    if args.stoch_tf:
        cfg["stoch_timeframes"] = _parse_tfs(args.stoch_tf) or cfg["stoch_timeframes"]
    if args.kmax is not None:
        cfg["stoch_k_max"] = min(1.0, max(0.0, args.kmax))

    if args.once:
        run_scan(tg, cfg, args.workers, only_new=False, reason="manual")
        return
    if args.scan_new:
        if cfg["paused"]:
            return
        run_scan(tg, cfg, args.workers, only_new=True, reason="auto")
        return

    ctx = {"workers": args.workers, "next_run": None}
    stop = threading.Event()
    tg.send_text("🟢 اسکنر MEXC روشن شد.\n\n" + settings_text(cfg) + "\n\n/help برای دستورها", silent=True)
    threading.Thread(target=scheduler_loop, args=(tg, ctx, stop), daemon=True).start()
    if not args.no_start_scan and os.getenv("KT_SCAN_ON_START", "1") != "0" and not cfg["paused"]:
        threading.Thread(target=run_scan, args=(tg, cfg, args.workers), kwargs={"reason": "auto"}, daemon=True).start()
    if args.dry_run:
        # no command polling without Telegram; just keep the scheduler alive
        try:
            while True:
                time.sleep(3600)
        except KeyboardInterrupt:
            return
    try:
        command_loop(tg, ctx, stop)
    except KeyboardInterrupt:
        stop.set()


if __name__ == "__main__":
    main()
