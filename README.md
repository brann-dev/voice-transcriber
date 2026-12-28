# Voice Transcriber

A private, local-first meeting and audio transcriber designed so anyone can use it without touching a command line.

- **Nothing joins your call** and **nothing leaves your computer**.
- **Live meetings + drag-and-drop files:** Records your microphone and computer audio (Zoom, Teams, Google Meet, Discord, videos, podcasts) — on Windows it uses native WASAPI loopback with **no virtual audio cable required**.
- **Switchable local speech models (Apache 2.0):**
  - **Cohere Transcribe 2.0 (2B)** & **Cohere 2.0 Nano (450M)** — top English & call-audio accuracy, 14 languages, optional **Clean mode** (strips "um"/"uh" fillers) and language pinning.
  - **Qwen3-ASR 1.7B** & **0.6B** — 52 languages & dialects plus custom teammate names / jargon prompting.
- **Speaker identification (optional, CPU):** NVIDIA Nemotron 3 Diarization separates up to 8 speakers and recognizes saved teammate voices without taking GPU VRAM.
- **Summaries your way:** One-click **Copy Transcript** / **Copy + AI Summary Prompt** (ready to paste into ChatGPT or Claude), *plus* optional 100% offline **Local Summary & Standup Notes** using a compact local model (`Qwen 3.5 4B` or `Gemma 4 E4B`) that only loads after the meeting finishes.
- **System-tray app:** Runs quietly in the tray and opens in your browser — accidentally closing the tab never stops an active recording.

---

## Easiest install (Windows — no command line)

1. Push this repo to GitHub and trigger the **Test & Build Installers** workflow (or push a `v0.1.0` tag) — GitHub Actions automatically builds **`VoiceTranscriber-Setup.exe`** with zero Windows setup needed on your side.
2. Send `VoiceTranscriber-Setup.exe` to whoever wants to use it.
3. They double-click the installer (installs per-user, no admin prompt), open **Voice Transcriber** from the Start Menu, and click **Models & Setup**:
   - Click **Install llama.cpp** (auto-picks NVIDIA CUDA if they have an NVIDIA card, or Vulkan/CPU otherwise).
   - Click **Install FFmpeg** (for dragging in MP3/MP4/M4A files).
   - Click **Download** on the **Recommended** speech model (**Cohere Transcribe 2.0** on NVIDIA ≥6 GB, or **Cohere 2.0 Nano** on lighter laptops), and optionally Speaker ID and a Local Summary model.
4. Go to **Record & Files**, wear headphones, and click **Start Meeting Recording**.

---

## Running from source (Windows, macOS, or Linux)

Requires Python 3.11+ (the pre-built UI is already bundled in `transcriber/static/`, so Node is only needed if you edit the UI):

```bash
# Linux / macOS
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements-base.txt
# Optional: speaker identification (Nemotron 3 Diarization on CPU)
# pip install -r requirements-diarize.txt
python3 launcher.py
```

```powershell
# Windows (PowerShell)
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements-windows.txt
# Optional: speaker identification
# pip install --index-url https://download.pytorch.org/whl/cpu torch
# pip install numpy transformers
python launcher.py
```

### Editing the React UI

```bash
cd ui
npm install
npm run dev      # live dev UI at http://127.0.0.1:5173 (proxies /api to :9965)
npm run build    # rebuilds transcriber/static/
npm test         # runs Vitest unit tests
```

### Building the Windows installer locally

On a Windows machine with Python 3.12+, Node 22+, and [Inno Setup 6](https://jrsoftware.org/isinfo.php):

```powershell
.\packaging\build-windows.ps1 -IncludeDiarize
```

Outputs `dist\installer\VoiceTranscriber-Setup.exe`.

---

## Where your data lives

Everything stays in one local folder (click **Settings → Open Transcripts Folder** inside the app):

- **Windows:** `%LOCALAPPDATA%\VoiceTranscriber\`
- **macOS:** `~/Library/Application Support/VoiceTranscriber/`
- **Linux:** `~/.local/share/voice-transcriber/`

Override anytime with `VT_DATA_DIR=/path/to/folder` (or `VT_LLAMA_SERVER` / `VT_FFMPEG` to point at existing binaries).

---

## Tests

```bash
python3 -m unittest discover -s tests -v
cd ui && npm run typecheck && npm test
```
