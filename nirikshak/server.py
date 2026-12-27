"""Operator dashboard: stdlib HTTP server, no extra dependencies.

GET /              page (polls the API every second)
GET /api/recent    last inspections with advice
GET /api/stats     counts and latency per decision, line trend
GET /api/causes    where defects keep appearing and what to check first
GET /frame.jpg     latest annotated frame
GET /api/station   camera station status, if the page is the camera (station.py)
POST /api/photo, /api/mode, /api/stack   accepted only from the phone itself
"""
from __future__ import annotations

import json
import threading
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from .agent.ask import LogAssistant
from .causes import analyse
from .station import MAX_PHOTO, Station
from .store import Store

CAUSE_BOARDS = 50          # the pattern should describe the process as it is now

PAGE = """<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Nirikshak QC</title><meta name="theme-color" content="#0b0f17"><link rel="manifest" href="/manifest.json"><link rel="icon" href="/icon.svg"><style>
:root{--bg:#0b0f17;--panel:#121826;--panel2:#171f30;--line:#232d42;--tx:#e8edf7;--mut:#8b97b0;--pass:#22c55e;--rej:#ef4444;--esc:#f59e0b;--acc:#38bdf8}
*{box-sizing:border-box}body{margin:0;background:radial-gradient(1200px 600px at 80% -10%,#15213a 0,var(--bg) 60%);color:var(--tx);font:14px/1.45 Inter,system-ui,Segoe UI,sans-serif}
header{display:flex;align-items:center;gap:14px;padding:14px 22px;border-bottom:1px solid var(--line);background:rgba(11,15,23,.8);backdrop-filter:blur(8px);position:sticky;top:0;z-index:5}
.logo{width:34px;height:34px;border-radius:9px;background:linear-gradient(135deg,#38bdf8,#6366f1);display:grid;place-items:center;font-weight:800;color:#fff}
h1{font-size:17px;margin:0;letter-spacing:.2px}h1 span{display:block;font-size:11.5px;font-weight:500;color:var(--mut)}
.sp{flex:1}.pill{display:flex;align-items:center;gap:7px;padding:6px 12px;border:1px solid var(--line);border-radius:99px;color:var(--mut);font-size:12px}
.dot{width:8px;height:8px;border-radius:50%;background:var(--pass);box-shadow:0 0 0 0 rgba(34,197,94,.6);animation:p 1.6s infinite}
@keyframes p{70%{box-shadow:0 0 0 8px rgba(34,197,94,0)}100%{box-shadow:0 0 0 0 rgba(34,197,94,0)}}
main{display:grid;grid-template-columns:minmax(0,1.35fr) minmax(0,1fr);gap:18px;padding:18px 22px;max-width:1500px;margin:auto}
.card{background:var(--panel);border:1px solid var(--line);border-radius:14px;padding:14px}
.hd{display:flex;justify-content:space-between;align-items:center;margin-bottom:10px;color:var(--mut);font-size:12px;text-transform:uppercase;letter-spacing:.8px;font-weight:600}
.vw{position:relative;border-radius:10px;overflow:hidden;background:#000;min-height:160px}.vw img{display:block;width:100%}
.badge{position:absolute;left:12px;bottom:12px;padding:5px 11px;border-radius:8px;font-weight:700;font-size:13px;color:#fff}
.b-REJECT{background:var(--rej)}.b-PASS{background:var(--pass)}.b-ESCALATE{background:var(--esc);color:#111}
.kp{display:grid;grid-template-columns:repeat(4,1fr);gap:12px;margin-top:14px}
.k{background:var(--panel2);border:1px solid var(--line);border-radius:12px;padding:12px 14px;border-top:3px solid var(--c)}
.k small{color:var(--mut);font-size:11.5px;text-transform:uppercase;letter-spacing:.7px}.k b{display:block;font-size:28px;margin-top:2px}
.bar{display:flex;height:10px;border-radius:99px;overflow:hidden;background:var(--panel2);margin:14px 0 6px}.bar i{display:block;transition:width .5s}
.lg{display:flex;gap:16px;color:var(--mut);font-size:12px}.lg u{text-decoration:none}.lg u:before{content:"";display:inline-block;width:8px;height:8px;border-radius:50%;background:var(--c);margin-right:6px}
svg{width:100%;height:56px;display:block;margin-top:6px}
.ev{background:var(--panel2);border:1px solid var(--line);border-left:4px solid var(--c);border-radius:12px;padding:12px 14px;margin-bottom:10px;animation:in .35s}
@keyframes in{from{opacity:0;transform:translateY(6px)}}
.r1{display:flex;gap:8px;align-items:center;flex-wrap:wrap}.tag{font-size:11px;font-weight:700;padding:3px 8px;border-radius:6px;background:var(--c);color:#fff}
.chip{font-size:11.5px;padding:3px 8px;border-radius:6px;border:1px solid var(--line);color:var(--mut)}.fr{margin-left:auto;color:var(--mut);font-size:12px}
.act{margin-top:9px;padding:10px 12px;border-radius:9px;background:#0e1524;border:1px solid var(--line)}
.act b{font-size:14px}.u{font-size:11px;padding:2px 7px;border-radius:5px;margin-left:6px;background:#26324d;color:var(--acc);font-weight:600;text-transform:uppercase}
.act p{margin:5px 0 0;color:#c8d1e4}.act small{display:block;margin-top:5px;color:var(--mut)}
.run{color:var(--mut);margin-top:8px;font-size:12.5px}.empty{color:var(--mut);padding:30px;text-align:center}
.ask form{display:flex;gap:8px}.ask input{flex:1;min-width:0;padding:11px 13px;border-radius:9px;border:1px solid var(--line);background:#0e1524;color:var(--tx);font:inherit;font-size:16px}
.ask button{padding:9px 14px;border-radius:9px;border:1px solid var(--line);background:#26324d;color:var(--tx);font:inherit;font-weight:600;cursor:pointer}
.ask form button{background:#0369a1;border-color:#0369a1}.ask :focus-visible{outline:2px solid var(--acc);outline-offset:2px}
.qs{display:flex;gap:7px;flex-wrap:wrap;margin-top:10px}.qs button{font-weight:500;font-size:12.5px;padding:7px 10px}
#aa:not(:empty){margin-top:12px;padding:12px 13px;border-radius:9px;background:#0e1524;border:1px solid var(--line)}#aa button{margin-top:9px}
.cam{margin-bottom:16px}.cam video{display:block;width:100%;border-radius:10px;background:#000;max-height:58vh;object-fit:contain}
.cam video[hidden],.vw img:not([src]){display:none}
.say{display:flex;align-items:center;gap:12px;padding:13px 15px;border-radius:10px;background:#0e1524;border:1px solid var(--line);border-left:6px solid var(--c,#8b97b0);font-size:19px;font-weight:700;margin-top:10px}
.say small{font-size:14px;font-weight:500;color:#c8d1e4}.cb{display:flex;gap:8px;margin-top:10px;flex-wrap:wrap}
.cb button{flex:1;min-width:0;min-height:46px;border-radius:9px;border:1px solid var(--line);background:#26324d;color:var(--tx);font:inherit;font-size:15px;font-weight:600;cursor:pointer}
.cb button[aria-pressed=true],#cs{background:#0369a1;border-color:#0369a1}.cb :focus-visible{outline:2px solid var(--acc);outline-offset:2px}
.stk{margin-bottom:16px}.lay{display:grid;gap:8px;margin-top:10px}.lay div{display:flex;align-items:center;gap:8px;padding:9px 12px;border-radius:9px;background:#0e1524;border:1px solid var(--line);border-left:5px solid var(--c)}
.lay span{flex:1;color:#c8d1e4}.lay button{min-height:38px;padding:6px 12px;border-radius:8px;border:1px solid var(--line);background:#26324d;color:var(--tx);font:inherit;font-weight:600;cursor:pointer}
.cm{display:flex;gap:14px;align-items:flex-start;margin-top:8px}.cm svg{width:132px;height:132px;flex:none;border:1px solid #2a3550;border-radius:8px;background:#0d1424}
.cm p{margin:4px 0 10px;font-size:13px;line-height:1.45}.cm b{font-size:13px}.cm small{display:block;color:#8b97b0;margin-top:3px}
@media(max-width:900px){main{grid-template-columns:1fr;padding:12px}.kp{grid-template-columns:repeat(2,1fr)}}
</style></head><body>
<header><div class="logo">N</div><h1>Nirikshak<span>On-device industrial quality control · Arm SoC · Llama 3.2 1B</span></h1><div class="sp"></div>
<div class="pill"><span class="dot"></span><span id="st">live</span></div></header>
<main><section><div class="card cam" id="cam" hidden><div class="hd"><span>Camera</span><span id="ct"></span></div>
<video id="v" playsinline muted hidden></video><div class="say" id="cy" aria-live="polite"><span id="c1"></span><small id="c2"></small></div>
<div class="cb"><button id="cs">Start camera</button></div><div class="cb"><button id="mi" aria-pressed="true">Inspect</button><button id="mt" aria-pressed="false">Teach good boards</button></div></div>
<div class="card stk" id="stk" hidden><div class="hd"><span>Layers before pressing</span><span id="sp1"></span></div>
<div class="say" id="sv" aria-live="polite"></div><div class="lay" id="ly"></div><div class="cb"><button id="sn">Next board</button></div></div>
<div class="card"><div class="hd"><span>Live inspection</span><span id="fn"></span></div>
<div class="vw"><img id="f" alt="frame"><div class="badge" id="bd" style="display:none"></div></div>
<div class="kp" id="k"></div></div></section>
<section><div class="card"><div class="hd"><span>Line health</span><span id="lat"></span></div>
<div class="bar" id="bar"></div><div class="lg"><u style="--c:var(--pass)">Pass</u><u style="--c:var(--rej)">Reject</u><u style="--c:var(--esc)">Escalate</u></div>
<svg id="sp" viewBox="0 0 300 56" preserveAspectRatio="none"></svg></div>
<div class="card cau" id="cau" hidden style="margin-top:16px"><div class="hd"><span>Where defects keep appearing</span><span id="cn"></span></div>
<div class="cm"><svg id="cv" viewBox="0 0 660 660" role="img" aria-label="Board map of defect positions"></svg><div id="cx"></div></div>
<div class="lg"><u style="--c:var(--rej)">Extra copper</u><u style="--c:var(--acc)">Missing copper</u></div></div>
<div class="card ask" style="margin-top:16px"><div class="hd"><span>Ask about the inspections</span></div>
<form id="af"><input id="aq" maxlength="160" placeholder="How many boards were rejected today?" aria-label="Question"><button>Ask</button></form>
<div class="qs" id="qs"></div><div id="aa" aria-live="polite"></div></div>
<div class="hd" style="margin:16px 4px 10px"><span>Defects and recommended actions</span></div><div id="ev"></div></section></main>
<script>
const esc=s=>String(s??'').replace(/[&<>"]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));
const CL={PASS:'var(--pass)',REJECT:'var(--rej)',ESCALATE:'var(--esc)'};
const src=a=>a.source==='policy'?'policy engine':(String(a.source).startsWith('llama')?'Llama 3.2 1B · ExecuTorch (on-device)':esc(a.source));
async function tick(){try{
 const s=await (await fetch('/api/stats')).json(),r=await (await fetch('/api/recent')).json();
 const c=d=>(s.decisions[d]||{}).count||0,P=c('PASS'),R=c('REJECT'),E=c('ESCALATE'),T=Math.max(1,P+R+E);
 document.getElementById('k').innerHTML=[['Pass',P,CL.PASS],['Reject',R,CL.REJECT],['Escalate',E,CL.ESCALATE],['Defect rate',(100*s.trend.defect_rate).toFixed(1)+'%','var(--acc)']]
  .map(x=>`<div class="k" style="--c:${x[2]}"><small>${x[0]}</small><b>${x[1]}</b></div>`).join('');
 document.getElementById('bar').innerHTML=[[P,CL.PASS],[R,CL.REJECT],[E,CL.ESCALATE]].map(x=>`<i style="width:${100*x[0]/T}%;background:${x[1]}"></i>`).join('');
 if(r.length){document.getElementById('f').src='/frame.jpg?'+Date.now();const l=r[0],b=document.getElementById('bd');b.style.display='block';b.className='badge b-'+l.decision;b.textContent=l.decision+' · p='+l.p_defect;
  document.getElementById('fn').textContent=l.frame+' · '+l.latency_ms+' ms';
  const ls=r.filter(e=>e.mode!=='invalid').slice(0,40).map(e=>e.latency_ms).reverse(),mx=Math.max(...ls,1),mn=Math.min(...ls);
  if(ls.length)document.getElementById('lat').textContent='latency p50 '+ls.slice().sort((a,b)=>a-b)[Math.floor(ls.length/2)].toFixed(0)+' ms';
  document.getElementById('sp').innerHTML='<polyline fill="none" stroke="#38bdf8" stroke-width="2" points="'+ls.map((v,i)=>(i*300/Math.max(1,ls.length-1)).toFixed(1)+','+(52-44*(v-mn)/Math.max(1,mx-mn)).toFixed(1)).join(' ')+'"/>';}
 const d=r.filter(e=>e.decision!=='PASS').slice(0,10);
 document.getElementById('ev').innerHTML=d.length?d.map(e=>{const a=e.advice,col=CL[e.decision];
  return `<div class="ev" style="--c:${col}"><div class="r1"><span class="tag">${e.decision}</span><b>${esc(e.top_label||(e.mode==='invalid'?'image not usable':'defect'))}</b>${e.top_severity?`<span class="chip">${esc(e.top_severity)}</span>`:''}<span class="fr">${esc(e.frame)} · ${e.dup_of?'same board, counted once':e.latency_ms+' ms'}</span></div>`+
  (a?`<div class="act"><b>${esc(a.action)}</b><span class="u">${esc(a.urgency)}</span><p>${esc(a.explanation||a.note||a.root_cause)}</p>${a.explanation||a.note?`<small>Likely cause: ${esc(a.root_cause)}</small>`:''}<small>Operator check: ${esc(a.operator_check)}<br>${src(a)}${a.stats&&a.stats.decode_tok_s?' · '+a.stats.decode_tok_s.toFixed(1)+' tok/s':''}</small></div>`:'<div class="run">Advisor running…</div>')+`</div>`}).join(''):'<div class="card empty">No defects yet</div>';
}catch(e){document.getElementById('st').textContent='offline'}}
async function cause(){try{const c=await (await fetch('/api/causes')).json(),e=document.getElementById('cau');e.hidden=!c.patterns.length;if(e.hidden)return;
 document.getElementById('cn').textContent='last '+c.boards+' boards';
 document.getElementById('cv').innerHTML=(c.strip?`<rect ${c.strip.axis==='x'?`x="${c.strip.at-25}" y="0" width="50" height="660"`:`x="0" y="${c.strip.at-25}" width="660" height="50"`} fill="#f59e0b" opacity=".28"/>`:'')+
  c.points.map(p=>`<circle cx="${p.x}" cy="${p.y}" r="11" fill="var(--${p.extra?'rej':'acc'})" opacity=".75"/>`).join('')+c.spots.map(s=>`<circle cx="${s.x}" cy="${s.y}" r="34" fill="none" stroke="#f59e0b" stroke-width="9"/>`).join('');
 document.getElementById('cx').innerHTML=c.patterns.map(p=>`<b>${esc(p.title)}</b><p>${esc(p.text)}<small>Check first: ${esc(p.check)}</small></p>`).join('')}catch(e){}}
cause();setInterval(cause,4000);
const aa=document.getElementById('aa'),aq=document.getElementById('aq');let an=0;
async function ask(q){if(!q.trim())return;const n=++an;aq.value=q;aa.textContent='Looking…';
 try{const r=await (await fetch('/api/ask?q='+encodeURIComponent(q))).json();if(n!==an)return;aa.textContent=r.answer;
  if(r.did_you_mean){const b=document.createElement('button');b.textContent='Yes, ask that';b.onclick=()=>ask(r.did_you_mean);aa.append(document.createElement('br'),b)}
 }catch(e){if(n===an)aa.textContent='No connection to the inspection system. Try again.'}}
document.getElementById('af').onsubmit=e=>{e.preventDefault();ask(aq.value)};
for(const q of ['Give me a summary of today','What is the most common defect?','Why was the last board rejected?','Is quality getting worse?']){
 const b=document.createElement('button');b.textContent=q;b.onclick=()=>ask(q);document.getElementById('qs').append(b)}
const $=i=>document.getElementById(i),SC={...CL,taught:'var(--pass)',refused:'var(--esc)',hold:'var(--acc)'},SN={taught:'LEARNED',refused:'NOT SAVED'};
let stream=null;const H={'X-Nirikshak':'1'},local=window.isSecureContext&&!!navigator.mediaDevices;
function show(s){stack(s.stack);$('cam').hidden=false;$('cy').style.setProperty('--c',SC[s.state]||'#8b97b0');const big=SN[s.state]||(CL[s.state]?s.state:'');
 $('c1').textContent=big||s.text;$('c2').textContent=big?s.text:'';$('ct').textContent=s.taught.length+(s.taught.length===1?' board':' boards')+' learned';
 $('mi').setAttribute('aria-pressed',s.mode==='inspect');$('mt').setAttribute('aria-pressed',s.mode==='teach');$('mi').hidden=$('mt').hidden=$('cs').hidden=!local}
const LS={open:['#8b97b0','to check'],ok:['var(--pass)','passed'],'ok by person':['var(--pass)','passed by a person'],bad:['var(--rej)','rejected'],ask:['var(--esc)','a person must check']};let lk='';
const act=(d,l)=>fetch('/api/stack?do='+d+(l===undefined?'':'&layer='+l),{method:'POST',headers:H}).then(r=>r.json()).then(show).catch(()=>{});
function stack(k){$('stk').hidden=!k;if(!k)return;const key=JSON.stringify(k);if(key===lk)return;lk=key;
 $('sp1').textContent='Board '+k.panel;$('sv').textContent=k.text;$('sv').style.setProperty('--c',{ready:'var(--pass)',stop:'var(--rej)',wait:'var(--esc)'}[k.verdict]);$('sn').hidden=!local;
 $('ly').replaceChildren(...k.layers.map((s,i)=>{const d=document.createElement('div'),b=document.createElement('b'),t=document.createElement('span');d.style.setProperty('--c',LS[s][0]);b.textContent='Layer '+(i+1);t.textContent=LS[s][1];d.append(b,t);
  const add=(x,f)=>{const n=document.createElement('button');n.textContent=x;n.onclick=f;d.append(n)};
  if(local&&s==='ask')add('Checked, it is good',()=>act('checked',i));if(local&&(s==='bad'||s==='ask'))add('Replaced',()=>act('replaced',i));return d}))}
$('sn').onclick=()=>act('new');
async function stat(){try{const r=await fetch('/api/station');if(r.ok&&!stream)show(await r.json());return r.ok}catch(e){return true}}
const mode=m=>fetch('/api/mode?m='+m,{method:'POST',headers:H}).then(r=>r.json()).then(show).catch(()=>{});
$('mi').onclick=()=>mode('inspect');$('mt').onclick=()=>mode('teach');
function stop(){if(stream)stream.getTracks().forEach(t=>t.stop());stream=null;$('v').hidden=true;$('cs').textContent='Start camera'}
$('cs').onclick=async()=>{if(stream)return stop();
 try{stream=await navigator.mediaDevices.getUserMedia({audio:false,video:{facingMode:{ideal:'environment'},width:{ideal:1920},height:{ideal:1440}}})}
 catch(e){$('c1').textContent='No camera';$('c2').textContent=e.name==='NotAllowedError'?'Allow the camera for this page, then try again.':'The camera could not be opened. Close other camera apps.';return}
 const v=$('v'),me=stream;v.srcObject=me;v.hidden=false;$('cs').textContent='Stop camera';await v.play();
 try{navigator.wakeLock&&await navigator.wakeLock.request('screen')}catch(e){}
 const c=document.createElement('canvas');
 while(stream===me){const t=Date.now();
  if(!document.hidden&&v.videoWidth){c.width=v.videoWidth;c.height=v.videoHeight;c.getContext('2d').drawImage(v,0,0);
   try{const b=await new Promise(r=>c.toBlob(r,'image/jpeg',.9)),r=await fetch('/api/photo',{method:'POST',headers:H,body:b});if(stream===me)show(await r.json())}
   catch(e){$('c1').textContent='Not connected';$('c2').textContent='Start Nirikshak again.'}}
  await new Promise(r=>setTimeout(r,Math.max(60,250-(Date.now()-t))))}};
stat().then(ok=>{if(ok)setInterval(stat,1000)});
setInterval(tick,1000);tick();
</script></body></html>"""


ICON = ('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 192 192"><rect width="192" height="192" rx="40" fill="#0369a1"/>'
        '<path d="M58 138V54l76 84V54" fill="none" stroke="#fff" stroke-width="18" stroke-linecap="round" stroke-linejoin="round"/></svg>')
MANIFEST = {"name": "Nirikshak QC station", "short_name": "Nirikshak", "start_url": "/", "display": "standalone",
            "background_color": "#0b0f17", "theme_color": "#0b0f17",
            "icons": [{"src": "/icon.svg", "sizes": "any", "type": "image/svg+xml", "purpose": "any"}]}


class LiveState:
    def __init__(self) -> None:
        self.jpeg: bytes = b""
        self.lock = threading.Lock()

    def set(self, jpeg: bytes) -> None:
        with self.lock:
            self.jpeg = jpeg

    def get(self) -> bytes:
        with self.lock:
            return self.jpeg


def serve(store: Store, live: LiveState, host: str = "0.0.0.0", port: int = 8000,
          trend_window: int = 50, assistant: LogAssistant | None = None, station: Station | None = None) -> ThreadingHTTPServer:
    assistant = assistant or LogAssistant(store)

    known: dict = {"id": None}

    def causes() -> dict:
        """Worked out again only after a new inspection."""
        last = store.recent(1)
        if known["id"] != (key := last[0]["id"] if last else 0):
            known.update(id=key, map=analyse(store.recent(CAUSE_BOARDS, boards=True)))
        return known["map"]

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a) -> None:  # quiet
            pass

        def _send(self, body: bytes, ctype: str, code: int = 200) -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            try:
                self.wfile.write(body)
            except (BrokenPipeError, ConnectionResetError):   # the page was closed or reloaded meanwhile
                pass

        def do_GET(self) -> None:  # noqa: N802
            path = self.path.split("?")[0]
            if path == "/":
                self._send(PAGE.encode(), "text/html; charset=utf-8")
            elif path == "/api/recent":
                self._send(json.dumps(store.recent(50)).encode(), "application/json")
            elif path == "/api/stats":
                body = {"decisions": store.stats(), "trend": store.trend(trend_window)}
                self._send(json.dumps(body).encode(), "application/json")
            elif path == "/api/causes":
                self._send(json.dumps(causes()).encode(), "application/json")
            elif path == "/api/ask":
                q = urllib.parse.parse_qs(urllib.parse.urlparse(self.path).query).get("q", [""])[0]
                self._send(json.dumps(assistant.ask(q)).encode(), "application/json")
            elif path == "/api/station" and station:
                self._send(json.dumps(station.status()).encode(), "application/json")
            elif path == "/manifest.json":
                self._send(json.dumps(MANIFEST).encode(), "application/manifest+json")
            elif path == "/icon.svg":
                self._send(ICON.encode(), "image/svg+xml")
            elif path == "/frame.jpg" and live.get():
                self._send(live.get(), "image/jpeg")
            else:
                self._send(b"not found", "text/plain", 404)

        def do_POST(self) -> None:  # noqa: N802
            # Only the page on this phone may feed the camera or teach. The custom header stops other web sites open
            # in the same browser: they would need a CORS preflight, which is never granted.
            url = urllib.parse.urlparse(self.path)
            size = int(self.headers.get("Content-Length") or 0)
            if station is None:
                return self._send(b"not found", "text/plain", 404)
            if self.client_address[0] != "127.0.0.1" or not self.headers.get("X-Nirikshak"):
                return self._send(b"only from this device", "text/plain", 403)
            if url.path == "/api/photo" and 0 < size <= MAX_PHOTO:
                station.put(self.rfile.read(size))
            else:
                q = {k: v[0] for k, v in urllib.parse.parse_qs(url.query).items()}
                if url.path == "/api/stack" and station.stack:
                    layer = q.get("layer", "")
                    ok = station.act(q.get("do", ""), int(layer) if layer.isdigit() else None)
                else:
                    ok = url.path == "/api/mode" and station.set_mode(q.get("m", ""))
                if not ok:
                    return self._send(b"bad request", "text/plain", 400)
            self._send(json.dumps(station.status()).encode(), "application/json")

    httpd = ThreadingHTTPServer((host, port), H)
    threading.Thread(target=httpd.serve_forever, daemon=True, name="dashboard").start()
    return httpd
