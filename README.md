# SongScreen

Upload a song (or a clip of it). Whisper transcribes the lyrics with timing, Claude analyses meaning and mood and directs a
storyboard with fixed character descriptions, gpt-image-1 paints each scene, FFmpeg adds zoom/pan, cross-dissolves, subtitles
and your original audio. Edit any scene afterwards and re-export in 9:16, 16:9 or 1:1 at 30 or 60 FPS.

## Run it
1. Install Python 3.10+ and FFmpeg (with libass; standard builds include it). For Hindi or other non-Latin lyrics also install a Noto font.
2. `pip install -r requirements.txt`
3. Create `.env`:
   ```
   OPENAI_API_KEY=sk-...
   ANTHROPIC_API_KEY=sk-ant-...
   IMAGE_QUALITY=low        # low | medium | high
   ```
   gpt-image-1 needs a verified OpenAI organisation.
4. `uvicorn app:app --host 0.0.0.0 --port 8000`, then open http://localhost:8000 (on your phone: your computer's IP and port 8000).

## Use it from your phone, from anywhere (Render)
1. Put these files in a new private GitHub repository (`.gitignore` already keeps `.env` out).
2. On render.com: New > Blueprint > pick the repo. It reads `render.yaml`.
3. Enter the three secrets when asked: `OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `APP_PASSWORD` (your own login password).
4. When the deploy finishes, open the `https://...onrender.com` link on your phone. Your browser asks for a login:
   any username, and your `APP_PASSWORD`. Save the link to your home screen.

Notes:
- The app refuses to start online without `APP_PASSWORD`, so nobody else can spend your API credits.
- `render.yaml` uses a plan with about 2 GB RAM and a 10 GB disk for finished videos (paid; check current pricing).
  Smaller or free plans will likely run out of memory while rendering 1080p, and free disks are wiped on restart.
- Any Docker host (Fly.io, Railway, a VPS) works too: build the `Dockerfile`, set the three secrets, and mount a disk at the `JOBS_DIR` path.
- Delete old folders in `jobs/` now and then to free disk space.

## Cost and time
About one image per lyric line. Start with `IMAGE_QUALITY=low` and a 30-60 second clip.

## Not in this MVP yet
Real AI video clips (images with motion are used), scene duration editing, uploading your own replacement image,
title/end credits, reference-video pacing analysis, user accounts and cloud storage, a job queue (jobs run in threads).
