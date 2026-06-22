"""
VoiceText FastAPI — Railway deployment + PWA
Whisper large-v3-russian | телефонные звонки и совещания
"""

import os
import time
import uuid
import shutil
import subprocess
from pathlib import Path
from typing import Optional

import torch
import uvicorn
from fastapi import FastAPI, File, Form, HTTPException, UploadFile, BackgroundTasks
from fastapi.responses import HTMLResponse, JSONResponse, FileResponse, Response
from fastapi.middleware.cors import CORSMiddleware
from transformers import pipeline

# ─────────────────────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────────────────────
MODEL_ID    = os.getenv("WHISPER_MODEL", "antony66/whisper-large-v3-russian")
CHUNK_S     = int(os.getenv("WHISPER_CHUNK_S", "30"))
BATCH_SIZE  = int(os.getenv("WHISPER_BATCH_SIZE", "4"))
MAX_MB      = int(os.getenv("MAX_UPLOAD_MB", "300"))
PORT        = int(os.getenv("PORT", "8000"))

DATA_DIR   = Path(os.getenv("RAILWAY_VOLUME_MOUNT_PATH", "/data"))
CACHE_DIR  = DATA_DIR / "hf_cache"
UPLOAD_DIR = DATA_DIR / "uploads"
STATIC_DIR = Path(__file__).parent  # sw.js, manifest.json, иконки рядом с main.py
CACHE_DIR.mkdir(parents=True, exist_ok=True)
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

os.environ["HF_HOME"]            = str(CACHE_DIR)
os.environ["TRANSFORMERS_CACHE"] = str(CACHE_DIR)

ALLOWED_EXT = {".mp3", ".wav", ".m4a", ".ogg", ".flac", ".webm", ".mp4", ".aac", ".opus"}

# ─────────────────────────────────────────────────────────────
# DEVICE
# ─────────────────────────────────────────────────────────────
if torch.cuda.is_available():
    device, dtype = "cuda", torch.float16
    print(f"[device] CUDA: {torch.cuda.get_device_name(0)}")
elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
    device, dtype = "mps", torch.float16
    print("[device] Apple MPS")
else:
    device, dtype = "cpu", torch.float32
    print("[device] CPU")

# ─────────────────────────────────────────────────────────────
# LOAD MODEL
# ─────────────────────────────────────────────────────────────
print(f"\n[model] Загрузка {MODEL_ID} ...")
t0 = time.time()
asr = pipeline(
    "automatic-speech-recognition",
    model=MODEL_ID,
    torch_dtype=dtype,
    device=device,
    chunk_length_s=CHUNK_S,
    batch_size=BATCH_SIZE,
    return_timestamps=True,
)
print(f"[model] Готово за {time.time() - t0:.1f}s\n")

# ─────────────────────────────────────────────────────────────
# SOX
# ─────────────────────────────────────────────────────────────
SOX_AVAILABLE = shutil.which("sox") is not None

def preprocess_audio(input_path: Path) -> Path:
    if not SOX_AVAILABLE:
        return input_path
    out_path = input_path.with_suffix(".norm.wav")
    cmd = [
        "sox", str(input_path),
        "-r", "16000", "-c", "1", str(out_path),
        "norm", "-0.5",
        "compand", "0.3,1", "-90,-90,-70,-70,-60,-20,0,0", "-5", "0", "0.2"
    ]
    result = subprocess.run(cmd, capture_output=True, timeout=120)
    return out_path if result.returncode == 0 and out_path.exists() else input_path

def cleanup_files(*paths: Path):
    for p in paths:
        try:
            if p and p.exists():
                p.unlink()
        except Exception:
            pass

# ─────────────────────────────────────────────────────────────
# APP
# ─────────────────────────────────────────────────────────────
app = FastAPI(title="VoiceText API", version="1.0.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

# ─────────────────────────────────────────────────────────────
# PWA STATIC FILES
# ─────────────────────────────────────────────────────────────
@app.get("/manifest.json")
async def manifest():
    f = STATIC_DIR / "manifest.json"
    return FileResponse(f, media_type="application/manifest+json")

@app.get("/sw.js")
async def service_worker():
    f = STATIC_DIR / "sw.js"
    return FileResponse(f, media_type="application/javascript",
                        headers={"Service-Worker-Allowed": "/"})

@app.get("/icon-192.png")
async def icon192():
    return FileResponse(STATIC_DIR / "icon-192.png", media_type="image/png")

@app.get("/icon-512.png")
async def icon512():
    return FileResponse(STATIC_DIR / "icon-512.png", media_type="image/png")

@app.get("/offline", response_class=HTMLResponse)
async def offline():
    return """<!DOCTYPE html>
<html lang="ru">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>VoiceText — офлайн</title>
<style>
  body{font-family:system-ui,sans-serif;background:#0f0e0d;color:#d0ceca;
       display:flex;align-items:center;justify-content:center;min-height:100vh;
       flex-direction:column;gap:1rem;text-align:center;padding:2rem}
  .icon{font-size:3rem}
  h1{font-size:1.3rem;font-weight:600}
  p{color:#6b6966;font-size:.9rem;max-width:30ch}
  button{margin-top:.5rem;background:#0f7275;color:#fff;border:none;
         border-radius:8px;padding:.7rem 1.5rem;font-size:.9rem;cursor:pointer}
</style>
</head>
<body>
  <div class="icon">📡</div>
  <h1>Нет подключения</h1>
  <p>Для транскрибации нужен интернет — модель работает на сервере</p>
  <button onclick="location.reload()">Попробовать снова</button>
</body>
</html>"""

# ─────────────────────────────────────────────────────────────
# MAIN UI
# ─────────────────────────────────────────────────────────────
@app.get("/", response_class=HTMLResponse)
async def index():
    sox_badge = ("✅ sox — предобработка включена" if SOX_AVAILABLE
                 else "⚠️ sox не найден")
    return f"""<!DOCTYPE html>
<html lang="ru">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0, viewport-fit=cover">
<meta name="theme-color" content="#0f7275">
<meta name="apple-mobile-web-app-capable" content="yes">
<meta name="apple-mobile-web-app-status-bar-style" content="black-translucent">
<meta name="apple-mobile-web-app-title" content="VoiceText">
<link rel="manifest" href="/manifest.json">
<link rel="apple-touch-icon" href="/icon-192.png">
<title>VoiceText</title>
<style>
  *{{box-sizing:border-box;margin:0;padding:0}}
  :root{{
    --bg:#0f0e0d;--surface:#1a1917;--surface2:#111;
    --border:#2a2826;--text:#d0ceca;--muted:#6b6966;
    --primary:#0f7275;--primary-h:#0a5a5d;
    --success:#2a6e14;--radius:12px;
  }}
  body{{
    font-family:'Segoe UI',system-ui,sans-serif;
    background:var(--bg);color:var(--text);
    min-height:100dvh;
    padding:env(safe-area-inset-top,1rem) env(safe-area-inset-right,1rem)
            env(safe-area-inset-bottom,1rem) env(safe-area-inset-left,1rem);
    padding-top:max(env(safe-area-inset-top),1rem);
  }}
  .wrap{{max-width:720px;margin:auto;padding:0 1rem 5rem}}
  h1{{font-size:1.5rem;font-weight:700;color:#fff;margin-bottom:.2rem}}
  .sub{{color:var(--muted);font-size:.82rem;margin-bottom:1.5rem;font-family:monospace}}
  .card{{background:var(--surface);border:1px solid var(--border);border-radius:var(--radius);padding:1.25rem;margin-bottom:1rem}}
  h2{{font-size:.95rem;font-weight:600;margin-bottom:.9rem;color:#4fa8b0}}
  label{{display:block;font-size:.75rem;color:var(--muted);margin-bottom:.35rem;
         text-transform:uppercase;letter-spacing:.06em;font-family:monospace}}
  input[type=file]{{width:100%;background:var(--surface2);border:1px solid var(--border);
    color:var(--text);border-radius:8px;padding:.55rem .75rem;font-size:.9rem;margin-bottom:.9rem}}
  select{{width:100%;background:var(--surface2);border:1px solid var(--border);
    color:var(--text);border-radius:8px;padding:.55rem .75rem;font-size:.9rem;
    margin-bottom:.9rem;-webkit-appearance:none;appearance:none}}
  .btn{{display:block;width:100%;background:var(--primary);color:#fff;border:none;
    border-radius:8px;padding:.85rem 1.5rem;font-size:1rem;font-weight:600;
    cursor:pointer;transition:background .15s;-webkit-tap-highlight-color:transparent}}
  .btn:hover{{background:var(--primary-h)}}
  .btn:active{{transform:scale(.98)}}
  .btn:disabled{{opacity:.4;cursor:not-allowed}}
  #result{{background:var(--surface2);border:1px solid var(--border);border-radius:8px;
    padding:1rem;font-size:.9rem;line-height:1.75;min-height:80px;
    white-space:pre-wrap;word-break:break-word;margin-top:.75rem}}
  #status{{font-size:.78rem;font-family:monospace;color:var(--muted);margin-top:.5rem;min-height:1.2em}}
  .badge{{display:inline-block;padding:2px 8px;border-radius:9999px;font-size:.72rem;
    font-family:monospace;background:#1e3538;color:#4fa8b0;margin-bottom:1rem}}
  .info{{font-size:.78rem;color:var(--muted);line-height:1.65}}
  code{{background:var(--surface2);padding:2px 5px;border-radius:4px;font-family:monospace;font-size:.78rem}}
  .seg{{display:flex;gap:.75rem;margin-bottom:.5rem;border-bottom:1px solid #222;padding-bottom:.5rem}}
  .seg-time{{font-family:monospace;font-size:.72rem;color:#4fa8b0;min-width:100px;padding-top:2px;white-space:nowrap}}
  #tabs{{display:flex;gap:.25rem;margin-top:.75rem}}
  .tab{{padding:.3rem .8rem;font-size:.75rem;border-radius:6px 6px 0 0;
    background:var(--surface);border:1px solid var(--border);border-bottom:none;
    cursor:pointer;font-family:monospace;color:var(--muted)}}
  .tab.active{{background:var(--surface2);color:#4fa8b0}}
  .pane{{display:none}}.pane.active{{display:block}}
  .actions{{display:flex;gap:.5rem;margin-top:.75rem;flex-wrap:wrap}}
  .btn-sm{{padding:.4rem .9rem;font-size:.78rem;background:transparent;
    color:var(--muted);border:1px solid var(--border);border-radius:6px;cursor:pointer;
    -webkit-tap-highlight-color:transparent}}
  .btn-sm:hover,.btn-sm:active{{background:#222;color:var(--text)}}
  progress{{width:100%;height:4px;border-radius:9999px;margin-top:.5rem;accent-color:#4fa8b0}}
  #installBanner{{display:none;position:fixed;bottom:env(safe-area-inset-bottom,0);
    left:0;right:0;background:#0f7275;color:#fff;padding:.9rem 1.25rem;
    display:none;align-items:center;gap:.75rem;z-index:100;
    box-shadow:0 -4px 20px rgba(0,0,0,.4)}}
  #installBanner p{{flex:1;font-size:.88rem;font-weight:500}}
  #installBanner button{{background:rgba(255,255,255,.2);color:#fff;border:none;
    border-radius:6px;padding:.45rem .9rem;font-size:.82rem;cursor:pointer;white-space:nowrap}}
  #installBanner .close{{background:transparent;font-size:1.1rem;padding:.2rem .5rem}}
</style>
</head>
<body>
<div class="wrap">
  <h1>🎙 VoiceText</h1>
  <div class="sub">{MODEL_ID}</div>
  <div class="badge">{sox_badge}</div>

  <div class="card">
    <h2>Загрузить файл</h2>
    <label>Аудиофайл</label>
    <input type="file" id="fileInput" accept="audio/*,.mp3,.wav,.m4a,.ogg,.flac,.webm,.mp4,.opus">
    <label>Язык</label>
    <select id="langSelect">
      <option value="russian" selected>Русский</option>
      <option value="auto">Авто</option>
      <option value="english">English</option>
      <option value="german">Deutsch</option>
    </select>
    <button class="btn" id="transcribeBtn" onclick="transcribe()">Распознать речь</button>
    <progress id="prog" style="display:none" max="100"></progress>
    <div id="status"></div>
  </div>

  <div class="card" id="resultCard" style="display:none">
    <h2>Результат</h2>
    <div id="tabs">
      <div class="tab active" onclick="switchTab('text')">Текст</div>
      <div class="tab" onclick="switchTab('segs')">Сегменты</div>
    </div>
    <div id="pane-text" class="pane active"><div id="result"></div></div>
    <div id="pane-segs" class="pane"><div id="segments"></div></div>
    <div class="actions">
      <button class="btn-sm" onclick="copyText()">📋 Копировать</button>
      <button class="btn-sm" onclick="downloadTxt()">⬇ TXT</button>
      <button class="btn-sm" onclick="downloadSrt()">⬇ SRT</button>
      <button class="btn-sm" onclick="shareText()">↗ Поделиться</button>
    </div>
  </div>

  <div class="card">
    <h2>API</h2>
    <div class="info">
      <b>POST /transcribe</b> — <code>file</code> + <code>language</code><br>
      <b>GET /health</b> — статус · <b>GET /docs</b> — Swagger
    </div>
  </div>
</div>

<!-- Install Banner -->
<div id="installBanner">
  <p>📲 Установить как приложение</p>
  <button onclick="installApp()">Установить</button>
  <button class="close" onclick="hideBanner()">✕</button>
</div>

<script>
let lastResult = null;
let deferredPrompt = null;

// ── Service Worker ──
if ('serviceWorker' in navigator) {{
  navigator.serviceWorker.register('/sw.js')
    .then(() => console.log('[SW] registered'))
    .catch(e => console.warn('[SW] error', e));
}}

// ── PWA Install Banner ──
window.addEventListener('beforeinstallprompt', e => {{
  e.preventDefault();
  deferredPrompt = e;
  document.getElementById('installBanner').style.display = 'flex';
}});
window.addEventListener('appinstalled', () => {{
  document.getElementById('installBanner').style.display = 'none';
}});
function installApp() {{
  if (!deferredPrompt) return;
  deferredPrompt.prompt();
  deferredPrompt.userChoice.then(() => {{
    deferredPrompt = null;
    document.getElementById('installBanner').style.display = 'none';
  }});
}}
function hideBanner() {{
  document.getElementById('installBanner').style.display = 'none';
}}

// ── Transcribe ──
async function transcribe() {{
  const file = document.getElementById('fileInput').files[0];
  if (!file) {{ alert('Выберите файл'); return; }}
  const lang = document.getElementById('langSelect').value;
  const btn = document.getElementById('transcribeBtn');
  const status = document.getElementById('status');
  const prog = document.getElementById('prog');
  btn.disabled = true;
  prog.style.display = 'block';
  prog.removeAttribute('value');
  status.textContent = 'Загрузка файла...';
  const form = new FormData();
  form.append('file', file);
  form.append('language', lang);
  const t0 = Date.now();
  try {{
    status.textContent = 'Распознавание... (может занять минуту)';
    const res = await fetch('/transcribe', {{ method: 'POST', body: form }});
    if (!res.ok) {{ const err = await res.json(); throw new Error(err.detail || res.statusText); }}
    const data = await res.json();
    lastResult = data;
    const elapsed = ((Date.now() - t0) / 1000).toFixed(1);
    document.getElementById('result').textContent = data.text;
    const segs = document.getElementById('segments');
    segs.innerHTML = '';
    (data.chunks || []).forEach(c => {{
      const div = document.createElement('div');
      div.className = 'seg';
      const ts = c.timestamp || [0, 0];
      div.innerHTML = `<span class="seg-time">${{fmtTime(ts[0])}} → ${{fmtTime(ts[1])}}</span><span>${{c.text}}</span>`;
      segs.appendChild(div);
    }});
    document.getElementById('resultCard').style.display = 'block';
    status.textContent = `✅ Готово за ${{elapsed}}s · ${{data.word_count}} слов`;
    prog.value = 100;
    document.getElementById('resultCard').scrollIntoView({{ behavior: 'smooth', block: 'nearest' }});
  }} catch (e) {{
    status.textContent = '❌ ' + e.message;
    prog.style.display = 'none';
  }}
  btn.disabled = false;
}}

// ── Tabs ──
function switchTab(n) {{
  document.querySelectorAll('.tab').forEach(t => t.classList.remove('active'));
  document.querySelectorAll('.pane').forEach(p => p.classList.remove('active'));
  document.querySelector(`[onclick="switchTab('${{n}}')"]`).classList.add('active');
  document.getElementById('pane-' + n).classList.add('active');
}}

// ── Utils ──
function fmtTime(s) {{
  if (!s && s !== 0) return '?';
  return Math.floor(s / 60) + ':' + String(Math.floor(s % 60)).padStart(2, '0');
}}
function copyText() {{
  if (lastResult) navigator.clipboard.writeText(lastResult.text);
}}
function shareText() {{
  if (!lastResult) return;
  if (navigator.share) {{
    navigator.share({{ title: 'Транскрибация', text: lastResult.text }});
  }} else {{
    copyText();
    alert('Текст скопирован в буфер обмена');
  }}
}}
function downloadTxt() {{
  if (!lastResult) return;
  dl(lastResult.text, 'transcription.txt', 'text/plain');
}}
function downloadSrt() {{
  if (!lastResult) return;
  let srt = '';
  (lastResult.chunks || []).forEach((c, i) => {{
    const ts = c.timestamp || [0, 0];
    srt += `${{i+1}}\n${{toSrt(ts[0])}} --> ${{toSrt(ts[1])}}\n${{c.text.trim()}}\n\n`;
  }});
  if (!srt) srt = `1\n00:00:00,000 --> 00:00:00,000\n${{lastResult.text}}\n`;
  dl(srt, 'transcription.srt', 'text/plain');
}}
function dl(text, name, mime) {{
  const a = document.createElement('a');
  a.href = URL.createObjectURL(new Blob([text], {{ type: mime }}));
  a.download = name; a.click();
}}
function toSrt(sec) {{
  if (!sec && sec !== 0) sec = 0;
  const h = Math.floor(sec/3600), m = Math.floor((sec%3600)/60),
        s = Math.floor(sec%60), ms = Math.round((sec%1)*1000);
  return `${{String(h).padStart(2,'0')}}:${{String(m).padStart(2,'0')}}:${{String(s).padStart(2,'0')}},${{String(ms).padStart(3,'0')}}`;
}}
</script>
</body>
</html>"""

# ─────────────────────────────────────────────────────────────
# ENDPOINTS
# ─────────────────────────────────────────────────────────────
@app.get("/health")
async def health():
    return {{"status":"ok","model":MODEL_ID,"device":device,"sox":SOX_AVAILABLE}}


@app.post("/transcribe")
async def transcribe(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    language: Optional[str] = Form("russian"),
):
    ext = Path(file.filename or "audio.mp3").suffix.lower()
    if ext not in ALLOWED_EXT:
        raise HTTPException(400, f"Формат '{{ext}}' не поддерживается")
    content = await file.read()
    if len(content) / 1024 / 1024 > MAX_MB:
        raise HTTPException(413, f"Файл превышает лимит {{MAX_MB}}MB")
    tmp_path = UPLOAD_DIR / f"{{uuid.uuid4().hex}}{{ext}}"
    proc_path = None
    try:
        tmp_path.write_bytes(content)
        t0 = time.time()
        audio_path = tmp_path
        if SOX_AVAILABLE:
            proc_path = preprocess_audio(tmp_path)
            if proc_path != tmp_path:
                audio_path = proc_path
        lang = None if language == "auto" else language
        result = asr(
            str(audio_path),
            generate_kwargs={{"language": lang, "max_new_tokens": 444}},
            return_timestamps=True,
        )
        text = result.get("text", "").strip()
        chunks = result.get("chunks", [])
        return JSONResponse({{
            "text": text, "chunks": chunks,
            "word_count": len(text.split()),
            "duration_s": round(time.time() - t0, 2),
            "model": MODEL_ID, "language": language,
            "preprocessed": SOX_AVAILABLE,
        }})
    except Exception as e:
        raise HTTPException(500, str(e))
    finally:
        background_tasks.add_task(cleanup_files, tmp_path, proc_path)


if __name__ == "__main__":
    uvicorn.run("main:app", host="0.0.0.0", port=PORT, reload=False)
