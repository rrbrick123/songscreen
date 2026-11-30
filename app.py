"""SongScreen: song -> lyric-matched AI music video. Run: uvicorn app:app --host 0.0.0.0 --port 8000"""
import os, json, base64, subprocess, uuid, threading, traceback, time, secrets
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from dotenv import load_dotenv
from fastapi import FastAPI, UploadFile, File, Form, HTTPException, Request, Response
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from openai import OpenAI
import anthropic

load_dotenv()
ROOT = Path(__file__).parent
JOBS_DIR = Path(os.getenv("JOBS_DIR", ROOT / "jobs")); JOBS_DIR.mkdir(parents=True, exist_ok=True)
oa, cl = OpenAI(), anthropic.Anthropic()          # keys come from .env
LLM = os.getenv("CLAUDE_MODEL", "claude-sonnet-5-5")
IMG_Q = os.getenv("IMAGE_QUALITY", "low")          # low | medium | high
SIZES = {"9:16": (1080, 1920, "1024x1536"), "16:9": (1920, 1080, "1536x1024"), "1:1": (1080, 1080, "1024x1024")}
STYLES = {
 "Realistic cinematic": "photorealistic cinematic film still, anamorphic lens, dramatic lighting, film grain",
 "3D animation": "polished 3D animated feature-film look, soft global illumination",
 "Cartoon": "vibrant 2D cartoon animation, bold outlines, flat colours",
 "Anime": "high-quality anime film frame, painterly backgrounds, expressive lighting",
 "Bollywood cinematic": "lavish Bollywood cinematic frame, rich saturated colours, grand sets, dramatic romance",
 "Romantic aesthetic": "dreamy romantic aesthetic, golden hour, soft focus, warm pastel tones",
 "Fantasy": "epic fantasy concept art, magical atmosphere, volumetric light",
 "Historical": "historical period drama cinematography, authentic costumes and architecture",
 "Nature & landscapes": "breathtaking nature cinematography, sweeping landscapes, natural light",
 "Documentary": "naturalistic documentary photography, handheld realism, muted grade",
 "Devotional": "serene devotional imagery, divine glow, temple light, diyas, soft golden haze"}
JOBS, LOCK = {}, threading.Lock()
jd = lambda jid: JOBS_DIR / jid

def save(j):
    with LOCK: (jd(j["id"]) / "job.json").write_text(json.dumps(j))

def load(jid):
    if not jid.isalnum(): raise HTTPException(404)
    if jid not in JOBS:
        p = jd(jid) / "job.json"
        if not p.exists(): raise HTTPException(404)
        JOBS[jid] = json.loads(p.read_text())
    return JOBS[jid]

def status(j, msg, pct=None):
    j["status"] = msg
    if pct is not None: j["pct"] = pct
    save(j)

def ff(j, *a):
    r = subprocess.run(["ffmpeg", "-y", "-loglevel", "error", *a], cwd=jd(j["id"]), capture_output=True, text=True)
    if r.returncode: raise RuntimeError("ffmpeg failed: " + r.stderr[-300:])

def probe_duration(j):
    r = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", "in_audio"],
                       cwd=jd(j["id"]), capture_output=True, text=True)
    return float(r.stdout)

# ---------- AI steps ----------
def analyze_ref(j):
    ff(j, "-i", "ref_in", "-vf", "fps=1/5,scale=512:-2", "-frames:v", "6", "r%d.jpg")
    imgs = [{"type": "image", "source": {"type": "base64", "media_type": "image/jpeg",
             "data": base64.b64encode(f.read_bytes()).decode()}} for f in sorted(jd(j["id"]).glob("r*.jpg"))]
    r = cl.messages.create(model=LLM, max_tokens=400, messages=[{"role": "user", "content": imgs + [{"type": "text",
        "text": "Describe this video's visual style as a style guide for generating ORIGINAL imagery: colour grading, lighting, "
                "framing and camera movement, animation style, atmosphere. Max 80 words. Don't describe specific people or copyrighted content."}]}])
    return r.content[0].text

def transcribe(j):
    ff(j, "-i", "in_audio", "-vn", "-ac", "1", "-b:a", "64k", "t.mp3")
    with open(jd(j["id"]) / "t.mp3", "rb") as f:
        r = oa.audio.transcriptions.create(model="whisper-1", file=f, response_format="verbose_json",
                                           timestamp_granularities=["segment"])
    segs = []
    for s in r.segments:
        t = s.text.strip()
        if not t: continue
        if segs and s.end - s.start < 2: segs[-1]["text"] += " " + t   # merge very short lines
        else: segs.append({"start": s.start, "text": t})
    return r.language, segs

def storyboard(j, segs):
    lines = "\n".join(f"{i}: {s['text']}" for i, s in enumerate(segs))
    ref = f"\nReference style guide (match the look, never copy footage): {j['ref_style']}" if j.get("ref_style") else ""
    p = f"""You are a music video director and lyric analyst. Song language: {j['lang']}. Visual style: {STYLES[j['style']]}.{ref}
Lyric lines (index: text):
{lines}

Return ONLY JSON: {{"summary":"story of the song","mood":"...","characters":"fixed, detailed look of each recurring character (age, hair, clothing, features) so they stay identical in every scene","palette":"colour grading and lighting for the whole video","scenes":[{{"meaning":"what the line means + emotion (translate if not English)","prompt":"vivid image description that visually shows this exact line: characters by their fixed look, location, action, light","camera":"zoom_in|zoom_out|pan_left|pan_right"}}]}}
Rules: exactly one scene per lyric line, in order. Every scene must visually express that line's meaning, not random imagery. Same characters and world throughout, but vary location and composition so no two scenes look alike. No text or letters in images, no real people, no copyrighted characters."""
    r = cl.messages.create(model=LLM, max_tokens=8000, messages=[{"role": "user", "content": p}])
    t = r.content[0].text
    return json.loads(t[t.index("{"): t.rindex("}") + 1])

def make_image(j, s):
    sb = j["sb"]
    prompt = (f"{STYLES[j['style']]}. {sb['palette']} Recurring characters (keep identical): {sb['characters']} "
              f"Scene: {s['prompt']} No text, letters, logos or watermarks.")
    for a in range(3):
        try:
            r = oa.images.generate(model="gpt-image-1", prompt=prompt, size=SIZES[j["fmt"]][2], quality=IMG_Q)
            (jd(j["id"]) / f"s{s['i']}.png").write_bytes(base64.b64decode(r.data[0].b64_json))
            s["img"] = True; return
        except Exception:
            if a == 2: raise
            prompt = f"{STYLES[j['style']]}. Tasteful, family-friendly scene expressing: {s['meaning'] or s['text']}. No text."
            time.sleep(2)

# ---------- rendering ----------
def render_clip(j, i, key, W, H, fps, L):
    name = f"c{i}_{key}.mp4"
    if (jd(j["id"]) / name).exists(): return name
    N, Z = max(2, round(L * fps)), 0.18
    c = "ih/2-ih/zoom/2"
    mv = {"zoom_in": (f"1+{Z}*on/{N}", "iw/2-iw/zoom/2", c), "zoom_out": (f"1+{Z}-{Z}*on/{N}", "iw/2-iw/zoom/2", c),
          "pan_left": (f"1+{Z}", f"(iw-iw/zoom)*(1-on/{N})", c), "pan_right": (f"1+{Z}", f"(iw-iw/zoom)*on/{N}", c)}
    z, x, y = mv.get(j["scenes"][i].get("camera"), mv["zoom_in"])
    vf = (f"scale={W*2}:{H*2}:force_original_aspect_ratio=increase,crop={W*2}:{H*2},"
          f"zoompan=z='{z}':x='{x}':y='{y}':d={N}:s={W}x{H}:fps={fps},format=yuv420p")
    ff(j, "-i", f"s{i}.png", "-vf", vf, "-frames:v", str(N), "-c:v", "libx264", "-preset", "veryfast", "-crf", "18", "-an", name)
    return name

def srt(sc):
    f = lambda t: f"{int(t//3600):02}:{int(t%3600//60):02}:{int(t%60):02},{int(t%1*1000):03}"
    return "\n".join(f"{i+1}\n{f(s['t0'])} --> {f(max(s['t0'], s['t1']-0.1))}\n{s['text']}\n" for i, s in enumerate(sc))

def render(j):
    W, H, _ = SIZES[j["fmt"]]; fps, T = j["fps"], 0.6
    sc, n = j["scenes"], len(j["scenes"]); key = f"{W}x{H}_{fps}"
    names = []
    for i, s in enumerate(sc):
        status(j, f"Rendering scene {i+1} of {n}…", 85 + 13 * i // n)
        L = (s["t1"] - s["t0"]) + (T / 2 if i > 0 else 0) + (T / 2 if i < n - 1 else 0)
        names.append(render_clip(j, i, key, W, H, fps, L))
    status(j, "Joining scenes with your song…", 98)
    parts, prev = [], "[0:v]"
    for i in range(1, n):   # cross-dissolve centred on each lyric boundary
        parts.append(f"{prev}[{i}:v]xfade=transition=fade:duration={T}:offset={sc[i]['t0']-T/2:.3f}[v{i}]"); prev = f"[v{i}]"
    if j["subs"]:
        (jd(j["id"]) / "subs.srt").write_text(srt(sc))
        parts.append(f"{prev}subtitles=subs.srt:force_style='Alignment=2,FontSize=18,Outline=2,MarginV=40'[vo]")
    else: parts.append(f"{prev}null[vo]")
    ins = [x for nm in names for x in ("-i", nm)]
    ff(j, *ins, "-i", "in_audio", "-filter_complex", ";".join(parts), "-map", "[vo]", "-map", f"{n}:a",
       "-c:v", "libx264", "-preset", "medium", "-crf", "19", "-c:a", "aac", "-b:a", "192k",
       "-t", f"{j['dur']:.2f}", "-movflags", "+faststart", "final.mp4")
    j["final"] = True; j["v"] = j.get("v", 0) + 1
    status(j, "Done", 100)

def pipeline(j):
    if (jd(j["id"]) / "ref_in").exists():
        status(j, "Studying your reference video…", 5); j["ref_style"] = analyze_ref(j)
    status(j, "Listening to the song and transcribing lyrics…", 10)
    j["lang"], segs = transcribe(j)
    if not segs: raise RuntimeError("No lyrics detected. Try a clearer clip with vocals.")
    j["dur"] = probe_duration(j)
    for i, s in enumerate(segs):
        s["i"] = i; s["t0"] = 0 if i == 0 else s["start"]
        s["t1"] = segs[i + 1]["start"] if i + 1 < len(segs) else j["dur"]
    status(j, "Understanding the lyrics and directing scenes…", 25)
    sb = storyboard(j, segs)
    j["sb"] = {k: sb.get(k, "") for k in ("summary", "mood", "characters", "palette")}
    for i, s in enumerate(segs):
        sc = sb["scenes"][i] if i < len(sb["scenes"]) else {}
        s.update(prompt=sc.get("prompt", s["text"]), camera=sc.get("camera", "zoom_in"), meaning=sc.get("meaning", ""))
    j["scenes"], j["done"] = segs, 0
    status(j, "Generating visuals…", 35)
    def task(s):
        make_image(j, s); j["done"] += 1
        status(j, f"Generating visuals ({j['done']}/{len(segs)})…", 35 + 50 * j["done"] // len(segs))
    with ThreadPoolExecutor(4) as ex: list(ex.map(task, segs))
    render(j)

def do_regen(j, i, image):
    if image:
        status(j, f"Regenerating scene {i+1}…", 50); make_image(j, j["scenes"][i])
        for p in jd(j["id"]).glob(f"c{i}_*.mp4"): p.unlink()
    render(j)

def run(jid, fn, *a):
    j = JOBS[jid]; j["busy"], j["error"] = True, None; save(j)
    try: fn(j, *a)
    except Exception as e:
        traceback.print_exc(); j["error"] = str(e)[:300]; j["status"] = "Failed"
    j["busy"] = False; save(j)

# ---------- API ----------
PW = os.getenv("APP_PASSWORD")   # login password (any username works)
if os.getenv("HOSTED") and not PW: raise SystemExit("Set APP_PASSWORD before hosting this app online.")
app = FastAPI()

@app.middleware("http")
async def gate(request: Request, call_next):
    if PW and request.url.path != "/healthz":
        ok = False
        h = request.headers.get("authorization", "")
        if h.startswith("Basic "):
            try: ok = secrets.compare_digest(base64.b64decode(h[6:]).decode().partition(":")[2], PW)
            except Exception: pass
        if not ok: return Response("Password required", 401, headers={"WWW-Authenticate": 'Basic realm="SongScreen"'})
    return await call_next(request)

@app.get("/healthz")
def healthz(): return "ok"

app.mount("/files", StaticFiles(directory=JOBS_DIR), name="files")

@app.get("/")
def home(): return FileResponse(ROOT / "index.html")

@app.get("/api/options")
def options(): return {"styles": list(STYLES), "formats": list(SIZES)}

@app.post("/api/jobs")
async def create(song: UploadFile = File(...), ref: UploadFile = File(None), style: str = Form("Realistic cinematic"),
                 fmt: str = Form("9:16"), fps: int = Form(30), subs: bool = Form(True)):
    if style not in STYLES or fmt not in SIZES or fps not in (30, 60): raise HTTPException(400, "Invalid options")
    jid = uuid.uuid4().hex; d = jd(jid); d.mkdir()
    (d / "in_audio").write_bytes(await song.read())
    if ref is not None and ref.filename: (d / "ref_in").write_bytes(await ref.read())
    j = JOBS[jid] = dict(id=jid, style=style, fmt=fmt, fps=fps, subs=subs, status="Queued", pct=0, scenes=[], busy=True)
    save(j); threading.Thread(target=run, args=(jid, pipeline), daemon=True).start()
    return {"id": jid}

@app.get("/api/jobs/{jid}")
def get_job(jid: str): return load(jid)

class Edit(BaseModel):
    prompt: str | None = None
    text: str | None = None
    image: bool = True

@app.post("/api/jobs/{jid}/scenes/{i}/regen")
def regen(jid: str, i: int, e: Edit):
    j = load(jid)
    if j.get("busy"): raise HTTPException(409, "Still working. Try again in a moment.")
    if not 0 <= i < len(j["scenes"]): raise HTTPException(404)
    s = j["scenes"][i]
    if e.prompt: s["prompt"] = e.prompt
    if e.text: s["text"] = e.text
    threading.Thread(target=run, args=(jid, do_regen, i, e.image), daemon=True).start()
    return {"ok": True}

class Export(BaseModel):
    fmt: str
    fps: int
    subs: bool

@app.post("/api/jobs/{jid}/export")
def export(jid: str, e: Export):
    j = load(jid)
    if j.get("busy"): raise HTTPException(409, "Still working. Try again in a moment.")
    if e.fmt not in SIZES or e.fps not in (30, 60): raise HTTPException(400, "Invalid options")
    j.update(fmt=e.fmt, fps=e.fps, subs=e.subs)
    threading.Thread(target=run, args=(jid, render), daemon=True).start()
    return {"ok": True}
