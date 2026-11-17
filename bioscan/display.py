"""Culture-health page for the Pi's screen.

Bound to 127.0.0.1 so it works without a network. Routes: / (page),
/stats (JSON), /video_feed (MJPEG), and POST /stage/confirm-home for the
"Slide is at start" button.
"""

import time

from flask import Flask, Response, abort, jsonify

from . import config

PAGE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>BioScan</title>
<style>
 :root{--bg:#101418;--panel:#1a2026;--text:#e8edf1;--muted:#8b98a5;--ok:#3ecf6e;--bad:#ff4d4f;--warn:#f0b429}
 body{margin:0;background:var(--bg);color:var(--text);font:16px system-ui,sans-serif}
 main{display:grid;grid-template-columns:2fr 1fr;gap:16px;padding:16px}
 img{width:100%;border-radius:8px;background:#000}
 .panel{background:var(--panel);border-radius:8px;padding:16px}
 .status{font-size:2.2rem;font-weight:700;text-transform:uppercase}
 .okay{color:var(--ok)} .critical{color:var(--bad)} .other{color:var(--warn)}
 .big{font-size:3rem;font-variant-numeric:tabular-nums}
 .muted{color:var(--muted)} #stub{display:none;background:var(--warn);color:#000;padding:6px 10px;border-radius:6px;font-weight:700}
 dl{display:grid;grid-template-columns:auto auto;gap:6px 12px;margin:0} dd{margin:0;text-align:right;font-variant-numeric:tabular-nums}
 #problems{display:none;grid-column:1/-1;background:var(--bad);color:#fff;border-radius:8px;padding:12px 16px;font-weight:600}
 #problems p{margin:4px 0}
 #home{display:none;margin-top:10px;font:inherit;font-weight:700;padding:10px 16px;border:0;border-radius:6px;background:#fff;color:#000;cursor:pointer}
 #checks{margin:8px 0 0;padding:0;list-style:none;font-size:.85rem} #checks li{margin:3px 0}
 .lvl-ok{color:var(--ok)} .lvl-warning{color:var(--warn)} .lvl-error{color:var(--bad)}
 @media (max-width:800px){main{grid-template-columns:1fr}}
</style></head><body><main>
 <section id="problems"><div id="problem-list"></div><button id="home" type="button">Slide is at start</button></section>
 <img src="/video_feed" alt="Live microscope feed">
 <section class="panel">
  <div id="stub">STUB MODEL - NOT REAL DATA</div>
  <div class="muted">Culture health</div>
  <div id="status" class="status other">-</div>
  <div id="activity" class="muted"></div>
  <div class="muted" style="margin-top:12px">Contamination (this pass)</div>
  <div id="ratio" class="big">-</div>
  <dl>
   <dt>Arthrospira platensis</dt><dd id="t">-</dd>
   <dt>Chlorella vulgaris</dt><dd id="c">-</dd>
   <dt>Grid stop</dt><dd id="stop">-</dd>
   <dt>Pass</dt><dd id="pass">-</dd>
   <dt>Last full pass</dt><dd id="last">-</dd>
   <dt>Last alert</dt><dd id="alert">none</dd>
   <dt>Emails waiting to send</dt><dd id="queued">0</dd>
  </dl>
  <p id="msg" class="muted"></p>
  <div class="muted">Start-up check</div>
  <ul id="checks"></ul>
 </section></main>
<script>
const $ = id => document.getElementById(id);
async function tick(){
 try{
  const s = await (await fetch('/stats')).json();
  $('status').textContent = s.status;
  $('status').className = 'status ' + (s.status === 'okay' || s.status === 'critical' ? s.status : 'other');
  $('ratio').textContent = (s.live_ratio*100).toFixed(2) + '%';
  $('t').textContent = s.live_target;
  $('c').textContent = s.live_contaminant;
  $('stop').textContent = s.stop_index + ' / ' + s.total_stops;
  $('pass').textContent = s.pass_number;
  $('last').textContent = s.last_pass ? (s.last_pass.ratio*100).toFixed(2) + '%' : '-';
  $('alert').textContent = s.last_alert ? s.last_alert.text : 'none';
  $('msg').textContent = s.message || '';
  $('stub').style.display = s.model_mode === 'stub' ? 'block' : 'none';
  $('activity').textContent = s.activity + (s.activity === 'waiting' && s.next_scan
      ? ' (next scan ' + new Date(s.next_scan*1000).toLocaleTimeString() + ')' : '');
  $('queued').textContent = s.queued_alerts;
  const problems = Object.values(s.problems || {});
  $('problems').style.display = problems.length ? 'block' : 'none';
  $('problem-list').replaceChildren(...problems.map(t => { const p = document.createElement('p'); p.textContent = t; return p; }));
  $('home').style.display = s.stage_uncertain ? 'inline-block' : 'none';
  $('checks').replaceChildren(...(s.checks || []).map(c => {
    const li = document.createElement('li');
    li.className = 'lvl-' + c.level;
    li.textContent = (c.ok ? 'OK ' : c.level === 'warning' ? 'WARN ' : 'FAIL ') + c.name + ': ' + c.detail;
    return li;
  }));
 }catch(e){}
}
$('home').onclick = async () => {
  if (confirm('Is the slide back at the start position (top-left grid cell)?')) {
    await fetch('/stage/confirm-home', {method: 'POST'});
  }
};
setInterval(tick, 500); tick();
</script></body></html>"""


def mjpeg_stream(state, fps=config.STREAM_FPS, max_frames=None):
    sent = 0
    while max_frames is None or sent < max_frames:
        jpeg = state.get_jpeg()
        if jpeg is not None:
            yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpeg + b"\r\n"
            sent += 1
        time.sleep(1.0 / fps)


def create_app(state, on_confirm_home=None):
    app = Flask(__name__)

    @app.get("/")
    def index():
        return PAGE

    @app.get("/stats")
    def stats():
        return jsonify(state.snapshot())

    @app.get("/video_feed")
    def video_feed():
        return Response(mjpeg_stream(state), mimetype="multipart/x-mixed-replace; boundary=frame")

    @app.post("/stage/confirm-home")
    def confirm_home():
        if on_confirm_home is None:
            abort(404)
        on_confirm_home()
        return jsonify({"ok": True})

    return app
