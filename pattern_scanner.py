"""Early continuation-pattern scanner built from real swing highs/lows.

V5 priorities:
- infer the larger trend first;
- isolate the most recent compression/accumulation zone;
- draw boundaries THROUGH actual yellow swing pivots (no artificial outward shift);
- alert during PRE-BREAKOUT, before a new high/low confirms the break;
- return one best current structure per candle/window family.
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
import pandas as pd

@dataclass(frozen=True)
class Line:
    slope: float
    intercept: float
    def y(self, x): return self.slope*x+self.intercept


def _pivots(df,start,end,order=2):
    highs=[]; lows=[]
    lo=max(start+order,order); hi=min(end-order,len(df)-order-1)
    for i in range(lo,hi+1):
        h=float(df.high.iloc[i]); l=float(df.low.iloc[i])
        if h>=float(df.high.iloc[i-order:i+order+1].max()): highs.append((i,h))
        if l<=float(df.low.iloc[i-order:i+order+1].min()): lows.append((i,l))
    return highs,lows


def _prior_trend(df,start):
    # Larger context than the pattern itself: slope + displacement.
    n=min(80,start)
    if n<16: return "flat"
    s=df.close.iloc[start-n:start].astype(float)
    x=np.arange(len(s),dtype=float)
    m=np.polyfit(x,s.values,1)[0]
    avg=max(abs(float(s.mean())),1e-12)
    drift=m*len(s)/avg
    q=max(4,len(s)//4)
    displacement=(float(s.iloc[-q:].mean())-float(s.iloc[:q].mean()))/avg
    score=.55*drift+.45*displacement
    return "up" if score>.008 else "down" if score<-.008 else "flat"


def _compression_start(df,end,max_window=120,min_bars=18):
    """Find the latest local accumulation/compression regime.

    We walk backwards and prefer the shortest mature region whose price range and
    ATR are compressed versus the preceding context. This prevents an old swing
    from pulling today's trendline far away from the current candles.
    """
    best=max(8,end-min_bars+1)
    for length in (24,30,38,48,60,76,96,120):
        if length>max_window: continue
        start=end-length+1
        if start<8: continue
        seg=df.iloc[start:end+1]
        avg=max(abs(float(seg.close.mean())),1e-12)
        rng=(float(seg.high.max())-float(seg.low.min()))/avg
        tr=(seg.high-seg.low).astype(float)
        atr=float(tr.tail(max(8,length//3)).mean())/avg
        pre=df.iloc[max(0,start-length//2):start]
        if len(pre)>=8:
            pavg=max(abs(float(pre.close.mean())),1e-12)
            prng=(float(pre.high.max())-float(pre.low.min()))/pavg
            patr=float((pre.high-pre.low).mean())/pavg
            compressed=(rng<=prng*1.05) or (atr<=patr*.92)
        else:
            compressed=True
        if compressed:
            best=start
            break
    return best


def _line_from_pair(a,b):
    if b[0]==a[0]: return None
    m=(b[1]-a[1])/(b[0]-a[0])
    return Line(float(m),float(a[1]-m*a[0]))


def _best_boundary(points,df,start,end,upper):
    """Fit a boundary only to one recent, contiguous swing cluster.

    Old isolated pivots are excluded even if they improve a regression-like fit.
    The line must be explained by actual recent yellow pivots and must not rely on
    a remote anchor from a previous market structure.
    """
    raw=[p for p in points if p[0]>=start]
    if len(raw)<2: return None,0,-1e18,[]

    # Keep the newest contiguous pivot cluster. A gap larger than this means the
    # older pivot belongs to a previous structure and cannot anchor today's line.
    zone_len=max(1,end-start+1)
    max_gap=max(8,min(18,int(zone_len*.22)))
    rev=[raw[-1]]
    for p in reversed(raw[:-1]):
        if rev[-1][0]-p[0] > max_gap:
            break
        rev.append(p)
    pts=list(reversed(rev))

    # If the newest cluster is too small, use only a bounded recent slice; never
    # reach far back merely to manufacture a two-point line.
    recent_floor=max(start,end-max(24,int(zone_len*.55)))
    pts=[p for p in pts if p[0]>=recent_floor]
    if len(pts)<2: return None,0,-1e18,[]

    avg=max(abs(float(df.close.iloc[start:end+1].mean())),1e-12)
    touch_tol=max(avg*.0028,1e-12)
    wick_tol=max(avg*.0022,1e-12)
    candidates=[]
    for a in range(len(pts)-1):
        for b in range(a+1,len(pts)):
            gap=pts[b][0]-pts[a][0]
            if gap<4 or gap>max(24,int(zone_len*.55)): continue
            line=_line_from_pair(pts[a],pts[b])
            if line: candidates.append((line,pts[a],pts[b]))

    best=None; bestscore=-1e18; besttouch=[]
    for line,a,b in candidates:
        touched=[p for p in pts if abs(p[1]-line.y(p[0]))<=touch_tol]
        if len(touched)<2: continue

        # Structural continuity: consecutive supporting touches cannot contain a
        # large time hole. This rejects XRP-style lines tied to an old remote low.
        st=sorted(touched)
        if any(st[k+1][0]-st[k][0] > max_gap for k in range(len(st)-1)):
            continue

        pen=0.; count=0
        for i in range(max(start,st[0][0]),end+1):
            edge=float(df.high.iloc[i] if upper else df.low.iloc[i])
            d=edge-line.y(i) if upper else line.y(i)-edge
            if d>wick_tol:
                count+=1; pen+=d/avg

        span=st[-1][0]-st[0][0]
        recency=end-st[-1][0]
        # Prefer 3+ actual touches, but strongly reward recent anchors and punish
        # lines whose last supporting pivot is stale.
        score=len(st)*34+span*.35-recency*2.2-count*20-pen*9000
        if score>bestscore:
            best,bestscore,besttouch=line,score,st
    if best is None: return None,0,-1e18,[]
    return best,len(besttouch),bestscore,besttouch


def _classify(upper,lower,df,start,end,trend):
    avg=max(abs(float(df.close.iloc[start:end+1].mean())),1e-12)
    flat=avg*.00010
    us,ls=upper.slope,lower.slope
    w0=upper.y(start)-lower.y(start); w1=upper.y(end)-lower.y(end)
    if w0<=0 or w1<=0: return None
    conv=w1<=w0*.90; parallel=abs(w1-w0)/w0<=.24
    fu,fl=abs(us)<=flat,abs(ls)<=flat
    if fu and fl: return "bullish_rectangle" if trend=="up" else "bearish_rectangle" if trend=="down" else "rectangle"
    if fu and ls>flat and conv: return "ascending_triangle"
    if fl and us<-flat and conv: return "descending_triangle"
    if us<-flat and ls>flat and conv: return "bullish_pennant" if trend=="up" else "bearish_pennant" if trend=="down" else "symmetrical_triangle"
    if us<-flat and ls<-flat and conv: return "falling_wedge"
    if us>flat and ls>flat and conv: return "rising_wedge"
    if parallel and us<-flat and ls<-flat and trend=="up": return "bullish_flag"
    if parallel and us>flat and ls>flat and trend=="down": return "bearish_flag"
    return None


def _expected_direction(pattern,trend):
    if pattern in {"ascending_triangle","bullish_rectangle","bullish_pennant","bullish_flag","falling_wedge"}: return "bullish"
    if pattern in {"descending_triangle","bearish_rectangle","bearish_pennant","bearish_flag","rising_wedge"}: return "bearish"
    return "bullish" if trend=="up" else "bearish" if trend=="down" else None


def _payload(name,line,x1,x2,color):
    return {"name":name,"x1":int(x1),"y1":line.y(x1),"x2":int(x2),"y2":line.y(x2),"color":color}


def _event(df,i,start,pattern,trend,direction,upper,lower,highs,lows,uhits,lhits,touches):
    close=float(df.close.iloc[i]); prev=float(df.close.iloc[i-1])
    u=upper.y(i); l=lower.y(i); uprev=upper.y(i-1); lprev=lower.y(i-1)
    width=max(u-l,1e-12); avg=max(abs(close),1e-12)
    du=(u-close)/avg; dl=(close-l)/avg
    # Earlier warning: alert when within 20% of pattern width or 0.45% of price.
    prox=max(width*.20/avg,.0045)
    side="upper" if direction=="bullish" else "lower" if direction=="bearish" else ("upper" if du<dl else "lower")
    margin=max(avg*.0008,width*.08)
    up_now=close>=u+margin; dn_now=close<=l-margin
    up_prev=prev>=uprev+margin; dn_prev=prev<=lprev-margin
    if up_now and up_prev: state="CONFIRMED BREAKOUT"; side="upper"; direction="bullish"
    elif dn_now and dn_prev: state="CONFIRMED BREAKOUT"; side="lower"; direction="bearish"
    elif up_now: state="BREAKOUT"; side="upper"; direction="bullish"
    elif dn_now: state="BREAKOUT"; side="lower"; direction="bearish"
    else:
        dist=du if side=="upper" else dl
        if dist>prox: return None
        if dist < -max(.001,margin/avg): return None
        state="PRE-BREAKOUT"
    entry=u if side=="upper" else l
    height=max(upper.y(start)-lower.y(start),width)
    buffer=max(height*.08,avg*.002)
    stop=l-buffer if direction=="bullish" else u+buffer
    target=entry+height if direction=="bullish" else entry-height
    risk=abs(entry-stop); reward=abs(target-entry)
    # Plot only pivots that support the chosen boundaries. These are the yellow dots
    # the red/blue lines are actually fitted through.
    support_pts=[]
    for kind,arr in (("high",uhits),("low",lhits)):
        for x,p in arr:
            support_pts.append({"label":"H" if kind=="high" else "L","index":int(x),"time":df.index[int(x)],"price":float(p),"kind":kind})
    draw_start=min([p["index"] for p in support_pts],default=start)
    dist_pct=abs(close-(u if side=="upper" else l))/avg*100
    return {"time":df.index[i],"open":float(df.open.iloc[i]),"high":float(df.high.iloc[i]),"low":float(df.low.iloc[i]),"close":close,
      "type":direction or "neutral","ratio":round(width/avg*100,3),"strength_percent":0,"crossed":["swing_high_low"],
      "pattern":pattern,"pattern_state":state,"breakout_side":side,"distance_to_breakout_pct":round(dist_pct,3),
      "pattern_lines":[_payload("resistance",upper,draw_start,i,"#ff3b30"),_payload("support",lower,draw_start,i,"#4fa3ff")],
      "pivots":support_pts,"move_pct":abs(target-close)/avg*100,"reversal_time":None,"age_bars":len(df)-1-i,
      "entry_price":entry,"stop_price":stop,"target_price":target,"risk_reward":reward/risk if risk else None,
      "pattern_window":i-start,"line_fit_score":float(touches),"prior_trend":trend,
      "structure_id":f"{pattern}:{round(upper.slope/avg,5)}:{round(lower.slope/avg,5)}:{draw_start}"}


def detect_patterns(df:pd.DataFrame,lookback_bars:int=6,min_window:int=24,max_window:int=120):
    if df is None or df.empty or len(df)<55: return []
    out=[]; first=max(50,len(df)-max(1,int(lookback_bars)))
    for i in range(first,len(df)):
        end=i-1
        base_start=_compression_start(df,end,max_window=max_window,min_bars=min_window)
        # Test a few nearby starts, all tied to the same recent accumulation zone.
        starts=sorted(set(max(8,base_start-d) for d in (0,6,12)))
        best=None; bestscore=-1e18
        for start in starts:
            length=end-start+1
            if length<min_window or length>max_window: continue
            highs,lows=_pivots(df,start,end,order=2)
            if len(highs)<2 or len(lows)<2: continue
            upper,ut,uscore,uhits=_best_boundary(highs,df,start,end,True)
            lower,lt,lscore,lhits=_best_boundary(lows,df,start,end,False)
            if not upper or not lower: continue
            # At least five total touches and at least two on each boundary. Three
            # touches on the approached side earns an early-warning bonus.
            if ut<2 or lt<2 or ut+lt<5: continue

            # Both boundaries must belong to the same live structure. Their first
            # supporting pivots may not be widely separated in time, and at least
            # one touch on each side must be recent.
            first_u=min(x for x,_ in uhits); first_l=min(x for x,_ in lhits)
            last_u=max(x for x,_ in uhits); last_l=max(x for x,_ in lhits)
            zone_len=max(1,end-start+1)
            sync_gap=max(8,min(18,int(zone_len*.22)))
            if abs(first_u-first_l)>sync_gap: continue
            if end-last_u>sync_gap or end-last_l>sync_gap: continue

            trend=_prior_trend(df,start)
            pattern=_classify(upper,lower,df,start,end,trend)
            if not pattern: continue
            w0=upper.y(start)-lower.y(start); w1=upper.y(end)-lower.y(end)
            if w0<=0 or w1<=0: continue
            direction=_expected_direction(pattern,trend)
            ev=_event(df,i,start,pattern,trend,direction,upper,lower,highs,lows,uhits,lhits,ut+lt)
            if not ev: continue
            approached=ut if ev["breakout_side"]=="upper" else lt

            # A confirmed breakout is meaningful only after the approached boundary
            # has at least three genuine structural touches. Otherwise downgrade it
            # to BREAKOUT rather than claiming confirmation from weak geometry.
            if ev["pattern_state"]=="CONFIRMED BREAKOUT" and approached<3:
                ev["pattern_state"]="BREAKOUT"

            score=(ut+lt)*25+min(length,70)*.2-ev["distance_to_breakout_pct"]*12
            if approached>=3: score+=28
            # PRE-BREAKOUT is intentionally preferred: the user wants the warning
            # before the fourth/new swing or the actual line break.
            if ev["pattern_state"]=="PRE-BREAKOUT": score+=35
            elif ev["pattern_state"]=="BREAKOUT": score+=10
            elif ev["pattern_state"]=="CONFIRMED BREAKOUT": score-=8
            if trend!="flat" and direction is not None: score+=8
            if score>bestscore: best,bestscore=ev,score
        if best:
            best["line_fit_score"]=round(bestscore,2); out.append(best)
    # De-duplicate repeated reports of the same live structure. Keep the earliest
    # PRE-BREAKOUT alert; otherwise keep the newest state change.
    groups={}
    for ev in out:
        key=ev.get("structure_id",ev["pattern"])
        if key not in groups: groups[key]=ev; continue
        old=groups[key]
        if ev["pattern_state"]=="PRE-BREAKOUT" and old["pattern_state"]!="PRE-BREAKOUT": groups[key]=ev
        elif ev["pattern_state"]==old["pattern_state"] and ev["time"]<old["time"]: groups[key]=ev
    vals=list(groups.values())
    vals.sort(key=lambda e:(e["pattern_state"]=="PRE-BREAKOUT",e["line_fit_score"],e["time"]),reverse=True)
    return vals[:1]
