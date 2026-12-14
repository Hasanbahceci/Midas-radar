#!/usr/bin/env python3
"""Midas Radar: public-list / Binance TRY intersection, alerts only."""
import argparse
import concurrent.futures as cf
import csv
import json
import logging
import os
import re
import statistics as st
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import requests
from bs4 import BeautifulSoup
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent
load_dotenv(ROOT / '.env')
DATA = ROOT / 'data'
DATA.mkdir(exist_ok=True)
BASE = 'https://data-api.binance.vision/api/v3/'
MIDAS = 'https://www.getmidas.com/canli-kripto/'
INTERVAL = max(120, int(os.getenv('SCAN_SECONDS', '600')))
MIN_VOL = float(os.getenv('MIN_24H_TRY_VOLUME', '500000'))
MIN_5_VOL = float(os.getenv('MIN_5M_TRY_VOLUME', '15000'))
MAX_SPREAD = float(os.getenv('MAX_SPREAD_PCT', '0.45'))
FEE = float(os.getenv('MIDAS_FEE_PCT', '0.15'))
STABLE = set('USDT USDC FDUSD TUSD DAI USDP EUR EURC TRY EURI USD1 USDE PYUSD USDS XUSD'.split())
log = logging.getLogger('radar')
local = threading.local()
lock = threading.Lock()
next_request = 0.0
blocked_until = 0.0


def session():
    if not hasattr(local, 'session'):
        local.session = requests.Session()
        local.session.headers['User-Agent'] = 'MidasRadar/1.0 (public market data)'
    return local.session


def api(path, **params):
    global next_request, blocked_until
    for attempt in range(2):
        with lock:
            now = time.monotonic()
            slot = max(now, next_request, blocked_until)
            next_request = slot + 0.20  # max five REST requests / second across threads
        time.sleep(max(0, slot - time.monotonic()))
        # Recheck shared backoff in case a different worker encountered a limit.
        with lock:
            delay = blocked_until - time.monotonic()
        if delay > 0:
            time.sleep(delay)
        try:
            r = session().get(BASE + path, params=params, timeout=(5, 12))
            if r.status_code in (429, 418):
                wait = max(60, int(r.headers.get('Retry-After', '120')))
                with lock:
                    blocked_until = max(blocked_until, time.monotonic() + wait)
                raise RuntimeError(f'Binance limit {r.status_code}; {wait}s shared backoff')
            r.raise_for_status()
            return r.json()
        except (requests.RequestException, ValueError) as e:
            if attempt == 1:
                raise RuntimeError(f'{path}: {e}') from e
            time.sleep(2)
    raise RuntimeError(path)


def parse_midas(html):
    soup = BeautifulSoup(html, 'html.parser')
    coins = set()
    for elem in soup.select('table.coin-table tbody tr td.first .info'):
        direct = ' '.join(str(x).strip() for x in elem.find_all(string=True, recursive=False)).strip()
        if re.fullmatch(r'[A-Z0-9]{1,20}', direct):
            coins.add(direct)
    return coins


def universe():
    # Official public list is refreshed each cycle; fail closed rather than widening to all Binance pairs.
    r = session().get(MIDAS, timeout=(5, 25)); r.raise_for_status()
    coins = parse_midas(r.text)
    if len(coins) < 100:
        raise RuntimeError(f'Midas public-list parser returned only {len(coins)} symbols; no scan')
    manual = ROOT / 'midas_verified.txt'
    if manual.exists():
        checked = {line.split('#')[0].strip().upper() for line in manual.read_text().splitlines()}
        coins &= checked - {''}
    ex = api('exchangeInfo')
    markets = {x['symbol']: x['baseAsset'] for x in ex['symbols']
               if x['status'] == 'TRADING' and x['quoteAsset'] == 'TRY'
               and x.get('isSpotTradingAllowed', False) and x['baseAsset'] in coins - STABLE}
    # Avoid heavy all-symbol 24h endpoint on a per-symbol basis: one bulk call per cycle.
    tickers = {x['symbol']: x for x in api('ticker/24hr') if x['symbol'] in markets}
    liquid = {s: a for s, a in markets.items() if float(tickers.get(s, {}).get('quoteVolume', 0)) >= MIN_VOL}
    log.info('Midas public/verified symbols=%s; matched TRY=%s; liquid=%s', len(coins), len(markets), len(liquid))
    (DATA/'universe.json').write_text(json.dumps({'utc': datetime.now(timezone.utc).isoformat(), 'midas': sorted(coins), 'matched': markets, 'liquid': liquid}, indent=2))
    return liquid


def closed(raw, interval_ms, now_ms=None):
    now = int(time.time()*1000) if now_ms is None else now_ms
    rows = [x for x in raw if int(x[6]) < now]
    if not rows or now - int(rows[-1][6]) > interval_ms + 15000:
        raise ValueError('stale candle series')
    if any(int(b[0])-int(a[0]) != interval_ms for a,b in zip(rows, rows[1:])):
        raise ValueError('missing candle')
    return rows


def candles(symbol, interval, limit, ms):
    return closed(api('klines', symbol=symbol, interval=interval, limit=limit), ms)


def volume(rows): return sum(float(x[7]) for x in rows)
def buy(rows): return sum(float(x[10]) for x in rows)
def ratio(rows): return buy(rows)/volume(rows) if volume(rows)>0 else 0.0
def change(a,b): return 100*(b/a-1) if a>0 else 0.0

def ema(values, n):
    v = st.mean(values[:n]); k = 2/(n+1)
    for x in values[n:]: v += k*(x-v)
    return v


def short_signal(rows):
    if len(rows) < 75: return None
    five, fifteen, prior = rows[-5:], rows[-15:], rows[-60:-15]
    c = float(rows[-1][4]); prev = float(rows[-6][4]); p60 = float(rows[-60][1])
    resistance = max(float(x[2]) for x in rows[-35:-5]); support = min(float(x[3]) for x in rows[-20:])
    v5 = volume(five); v15 = volume(fifteen); relative = v5/max(volume(prior)/9, 1)
    b5,b15 = ratio(five),ratio(fifteen)
    # Require pressure across multiple closed minutes, not one spectacular print.
    continuity = sum(ratio([x])>=.55 and float(x[7])>0 for x in five)
    if v5 < MIN_5_VOL or v15 < MIN_5_VOL*2 or b5 < .60 or b15 < .55 or continuity < 3 or relative < 1.7:
        return None
    if not 0 < change(prev,c) <= 3.0 or change(p60,c)>8.0: return None
    breakout = c > resistance and change(resistance,c)<=1.3
    early = c <= resistance and -0.9 <= change(resistance,c) <= 0 and (max(float(x[2]) for x in prior)/min(float(x[3]) for x in prior)-1)*100 <= 4
    if not (breakout or early): return None
    return {'kind':'GÜÇLÜ ALIŞ' if breakout else 'ERKEN İVME (izleme, teyit değil)', 'horizon':'5–60 dk', 'price':c, 'support':support, 'resistance':resistance, 'buy5':b5,'buy15':b15,'net15':2*buy(fifteen)-v15,'relative':relative, 'change5':change(prev,c)}


def swing_signal(h4, daily):
    if len(h4)<80 or len(daily)<60: return None
    c4=[float(x[4]) for x in h4]; cd=[float(x[4]) for x in daily]
    c=c4[-1]; e20=ema(c4,20); e50=ema(c4,50); d20=ema(cd,20); d50=ema(cd,50)
    r=max(float(x[2]) for x in h4[-31:-1]); s=min(float(x[3]) for x in h4[-7:]); v=volume(h4[-3:]); rel=v/max(volume(h4[-21:-3])/6,1)
    b=ratio(h4[-3:]); bd=ratio(daily[-3:]); near=-2.5<=change(r,c)<=2.0
    compressed=(max(float(x[2]) for x in h4[-19:-1])/min(float(x[3]) for x in h4[-19:-1])-1)*100 <= 12
    trend=c>e20>e50 and cd[-1]>d20>d50 and e20>ema(c4[:-3],20)
    reversal=c>e20 and e20>ema(c4[:-3],20) and cd[-1]>d20 and d20>ema(cd[:-3],20)
    if not (near and compressed and (trend or reversal) and rel>=1.5 and b>=.56 and bd>=.51 and v>=MIN_5_VOL*6 and 0<change(c4[-4],c)<=8): return None
    return {'kind':'ORTA VADE KIRILIM' if c>r else 'ORTA VADE HAZIRLIK (izleme, teyit değil)', 'horizon':'1–7 gün', 'price':c,'support':s,'resistance':r,'buy12h':b,'buy3d':bd,'net12h':2*buy(h4[-3:])-v,'relative':rel}


def confirm(symbol, signals):
    if not signals: return []
    depth = api('depth', symbol=symbol, limit=20)
    bids,asks=depth['bids'],depth['asks']
    if not bids or not asks: return []
    bid,ask=float(bids[0][0]),float(asks[0][0]); mid=(bid+ask)/2
    spread=change(bid,ask)
    if spread>MAX_SPREAD or bid<=0 or ask<bid: return []
    # Depth is supplementary, not proof of actual demand. Reject if the quote has drifted.
    accepted=[]
    for sig in signals:
        if abs(change(sig['price'],mid)) > (0.8 if 'buy5' in sig else 3.0): continue
        sig.update({'symbol':symbol,'price':mid,'spread':spread,'estimated_roundtrip_cost_pct':2*FEE+spread,'bid':bid,'ask':ask,'utc':datetime.now(timezone.utc).isoformat()})
        accepted.append(sig)
    return accepted


def evaluate(symbol):
    # Independent short / swing checks; failure in one horizon does not fabricate its signal.
    found=[]; errors=[]
    try:
        sig=short_signal(candles(symbol,'1m',91,60000))
        if sig: found.append(sig)
    except Exception as e: errors.append(f'short: {e}')
    try:
        h4=candles(symbol,'4h',121,14400000); day=candles(symbol,'1d',91,86400000)
        sig=swing_signal(h4,day)
        if sig: found.append(sig)
    except Exception as e: errors.append(f'swing: {e}')
    try: return confirm(symbol,found), errors
    except Exception as e: return [], errors+[f'depth: {e}']


def notify(message, dry=False):
    if dry: print(message); return
    token=os.getenv('TELEGRAM_BOT_TOKEN'); chat=os.getenv('TELEGRAM_CHAT_ID')
    if not token or not chat: raise RuntimeError('Set TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID in .env')
    try:
        r=session().post(f'https://api.telegram.org/bot{token}/sendMessage', json={'chat_id':chat,'text':message},timeout=15)
        if not r.ok or not r.json().get('ok'): raise RuntimeError(f'Telegram failed: HTTP {r.status_code}')
    except requests.RequestException:
        raise RuntimeError('Telegram connection failed') from None  # avoid logging the token-bearing URL


def format_msg(sig):
    p=lambda n: f'{n:.8f}'.rstrip('0').rstrip('.').replace('.',',')
    cash=lambda n: f'{n:,.0f}'.replace(',','.')
    s=sig
    ts=datetime.fromisoformat(s['utc']).astimezone(ZoneInfo('Europe/Istanbul')).strftime('%d.%m %H:%M:%S')
    lines=[f"{s['kind']} | {s['symbol']} | {s['horizon']}",f"{ts} | Binance Spot TRY (Midas fiyatı değil)",f"Fiyat {p(s['price'])} TL | Destek {p(s['support'])} | Direnç {p(s['resistance'])}",f"Hacim artışı {s['relative']:.2f}x | Spread %{s['spread']:.2f}"]
    if 'buy5' in s: lines.append(f"Agresif alış 5dk %{100*s['buy5']:.1f}, 15dk %{100*s['buy15']:.1f} | Net 15dk {cash(s['net15'])} TL")
    else: lines.append(f"Agresif alış 12s %{100*s['buy12h']:.1f}, 3g %{100*s['buy3d']:.1f} | Net 12s {cash(s['net12h'])} TL")
    lines.append(f"Tahmini çift yön komisyon+Binance spread %{s['estimated_roundtrip_cost_pct']:.2f}; Midas'ta doğrula. Sinyal garanti değildir.")
    return '\n'.join(lines)


def run(dry=False):
    markets=universe(); start=time.monotonic()
    statefile=DATA/'sent.json'
    state=json.loads(statefile.read_text()) if statefile.exists() else {}
    found=[]; failed=0
    with cf.ThreadPoolExecutor(max_workers=8) as pool:
        jobs={pool.submit(evaluate,s):s for s in markets}
        for f in cf.as_completed(jobs):
            try:
                signals, errors=f.result(); found+=signals
                if errors: failed+=1; log.warning('%s %s',jobs[f],'; '.join(errors))
            except Exception as e: failed+=1; log.warning('%s %s',jobs[f],e)
    # Stale results from unusually slow scans must not be sent.
    for s in sorted(found,key=lambda x:x['relative'],reverse=True):
        key=s['symbol']+'|'+s['kind']; now=time.time()
        if now-datetime.fromisoformat(s['utc']).timestamp()>180: continue
        cooldown=3600 if 'buy5' in s else 86400
        if now-state.get(key,0)<cooldown: continue
        try:
            notify(format_msg(s),dry)
            if not dry:
                state[key]=now; tmp=statefile.with_suffix('.tmp'); tmp.write_text(json.dumps(state)); tmp.replace(statefile)
            with (DATA/'signals.jsonl').open('a') as out: out.write(json.dumps(s,ensure_ascii=False)+'\n')
        except Exception as e: log.error('Notification not sent: %s',e)
    with (DATA/'scans.csv').open('a',newline='') as out: csv.writer(out).writerow([datetime.now(timezone.utc).isoformat(),len(markets),failed,len(found),round(time.monotonic()-start,1)])
    log.info('Cycle completed: %s markets, %s partial/full failures, %s signals, %.1fs',len(markets),failed,len(found),time.monotonic()-start)


def main():
    logging.basicConfig(level=logging.INFO,format='%(asctime)s %(levelname)s %(message)s')
    p=argparse.ArgumentParser(); p.add_argument('--once',action='store_true'); p.add_argument('--dry-run',action='store_true'); p.add_argument('--test-notification',action='store_true'); args=p.parse_args()
    if args.test_notification: notify('Midas Radar: bildirim testi başarılı.',args.dry_run); return
    if not args.dry_run and (not os.getenv('TELEGRAM_BOT_TOKEN') or not os.getenv('TELEGRAM_CHAT_ID')):
        p.error('Configure Telegram in .env or use --dry-run')
    while True:
        start=time.monotonic()
        try: run(args.dry_run)
        except Exception as e:
            log.error('Scan failed; no signals: %s',e)
            if args.once: raise SystemExit(1)
        if args.once: break
        time.sleep(max(5,INTERVAL-(time.monotonic()-start)))

if __name__=='__main__': main()
