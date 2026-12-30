"""Central Telegram notifications for Trader's Sharks v19.
Secrets are read from environment only; never hard-code the bot token.
"""
import os, html, requests


def _cfg():
    return os.getenv('TELEGRAM_BOT_TOKEN','').strip(), os.getenv('TELEGRAM_CHAT_ID','').strip()

def enabled():
    t,c=_cfg(); return bool(t and c)

def send_message(text, silent=False):
    token, chat_id=_cfg()
    if not token or not chat_id: return False
    try:
        r=requests.post(f'https://api.telegram.org/bot{token}/sendMessage', data={
            'chat_id':chat_id,'text':text,'parse_mode':'HTML','disable_notification':str(bool(silent)).lower()
        }, timeout=12)
        return r.ok
    except Exception: return False

def send_photo(path, caption=''):
    token, chat_id=_cfg()
    if not token or not chat_id or not path or not os.path.exists(path): return False
    try:
        with open(path,'rb') as f:
            r=requests.post(f'https://api.telegram.org/bot{token}/sendPhoto', data={'chat_id':chat_id,'caption':caption[:1024],'parse_mode':'HTML'}, files={'photo':f}, timeout=25)
        return r.ok
    except Exception: return False

def notify_signal(kind, symbol, timeframe='', state='', details=''):
    msg=(f'📡 <b>{html.escape(str(kind))}</b>\n'
         f'<b>Symbol:</b> {html.escape(str(symbol))}\n'
         f'<b>Timeframe:</b> {html.escape(str(timeframe))}\n'
         f'<b>State:</b> {html.escape(str(state))}')
    if details: msg += '\n' + html.escape(str(details))
    return send_message(msg)
