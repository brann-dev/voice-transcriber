# Voice Transcriber

Writes down your meetings, on your own computer.

- **Private.** Nothing joins your call and nothing you record leaves your computer. There is no account and no subscription.
- **Meetings and files.** It listens to your microphone and to what your computer plays (Zoom, Teams, Google Meet, Discord, a video), or you drop in a recording you already have.
- **Who said what.** Speaker labels tell the voices apart, and can learn the people you meet often.
- **Summaries, if you want them.** Copy a transcript with a ready-made prompt into ChatGPT or Claude, or add a summary model that writes recaps and action items without the internet.

## Install

### Windows

1. Download **VoiceTranscriber-Setup.exe** from the [latest release](https://github.com/brann-dev/voice-transcriber/releases/latest) and open it. It installs for you alone and asks for no administrator password.
2. Windows may say **"Windows protected your PC"**, because the app is not signed by a company. Choose **More info**, then **Run anyway**.
3. Open **Voice Transcriber** from the Start menu. It opens as a page in your browser and keeps running next to the clock (the blue microphone), so closing the page never stops a recording.

### Linux

Download **VoiceTranscriber-linux-x64.tar.gz** from the [latest release](https://github.com/brann-dev/voice-transcriber/releases/latest), unpack it and run `voice-transcriber` in the folder. Recording a live meeting needs `parecord`, which comes with PulseAudio and PipeWire (`pulseaudio-utils` or `libpulse`).

### Mac (experimental)

The Mac build is new and has had little use. Download **VoiceTranscriber-macos-arm64.zip** (Apple Silicon only), unpack it, then right-click the app and choose **Open** the first time, since it is not signed with an Apple developer account. Two things a Mac needs that the app cannot fetch itself:

- [FFmpeg](https://formulae.brew.sh/formula/ffmpeg) (`brew install ffmpeg`), for the microphone and for recordings you drop in.
- A helper such as [BlackHole](https://existential.audio/blackhole/) to record what the Mac itself plays. Without one, choose **My microphone only** on the Record page.

## First start

The app opens on **Setup**. Press **Download & install** under *Quick setup*: it looks at your computer, picks what suits it and fetches everything in one go.

| What | Why | Download |
| --- | --- | --- |
| The engine | Runs the models, on your graphics card when you have one | 30 MB to 800 MB (largest with an NVIDIA card on Windows) |
| Audio and video file support | Reads MP3, M4A, MP4 and other recordings | 70 MB to 210 MB |
| A speech model | Turns speech into text | 0.5 GB on a laptop, 2.3 GB with a graphics card |
| Speaker labels | Tells you who said each line | 0.7 GB |
| A summary model (optional) | Recaps and action items, offline | 3 GB |

Everything is downloaded once, from GitHub and Hugging Face, and kept on your computer. After that the app works without the internet.

**A small or old computer, or a slow connection?** Press **Use TinyASR instead** on that page. TinyASR is a speech model of about 40 MB that runs on any computer, without the engine and without a graphics card. It is less accurate than the other speech models, so take it when those are too much for the computer or for the connection.

## Use

- **Record a meeting:** open **Record & Files** and start the recording. Wear headphones, so that your microphone does not also pick up the other people from your speakers. Stop when the meeting is over; the transcript is saved as you go.
- **A recording you already have:** drop the file on the page.
- **Names:** in **Transcripts**, rename *Speaker 1* to the person's name. With *Keep the audio clips* ticked for that meeting you can also save their voice, and they are named by themselves next time.
- **Summaries:** open a transcript and press **Write a summary** or **Write status notes**, or press **Copy with AI prompt** and paste it into the assistant you already use.
- **Quit:** closing the browser page leaves the app running. To stop it, use **Quit** under **Settings** or in the menu of the blue microphone next to the clock.

### Which speech model?

Quick setup picks one for you. To choose yourself, open **Choose models yourself** under Setup.

| Model | Good for | Languages | Download |
| --- | --- | --- | --- |
| Cohere Transcribe 2.0 | The most accurate, with a mode that leaves out "um" and "uh". Wants a graphics card with 4 GB or more | 14 | 2.3 GB |
| Cohere Transcribe 2.0 Nano | Laptops without a graphics card | 14 | 0.5 GB |
| Qwen3-ASR 1.7B | Other languages, and spelling hints for names and jargon. Wants a graphics card with 4 GB or more | 52 | 2.5 GB |
| Qwen3-ASR 0.6B | The same on a laptop | 52 | 1.0 GB |
| TinyASR | Small and old computers, slow connections, and languages the others do not have. Less accurate, and it writes one language per recording | 73, in packs of one to six | About 40 MB a pack |

[TinyASR](https://github.com/dkaraush/tinyasr) is Telegram's speech model. It needs no engine and no graphics card, so it is ready a few seconds after you pick a language. It has no mode that leaves out "um" and "uh" and takes no spelling hints, and it does not find out the language by itself: it writes down the one you chose on the Record page, and speech in another language is left out or written wrongly. Several packs can be on the computer at once.

## Where your things are

Transcripts are plain text files (Markdown) that any editor opens. **Settings** has a button that opens their folder.

- **Windows:** `%LOCALAPPDATA%\VoiceTranscriber\`
- **Mac:** `~/Library/Application Support/VoiceTranscriber/`
- **Linux:** `~/.local/share/voice-transcriber/`

Uninstalling the app leaves this folder alone, so your transcripts stay. Delete the folder yourself to remove the downloaded models (several gigabytes) and everything else.

## If something does not work

- **Setup stops because a server could not be reached, or a download keeps getting interrupted:** press **Try again**. Downloads carry on from where they stopped, also after the app was closed.
- **"The engine cannot start on this computer":** under Setup, open **Choose models yourself** and press **Reinstall / Update** at step 1. Installing the updates Windows offers and the newest graphics driver also helps.
- **A model "does not fit in the memory that is free right now":** another program is using the graphics card or the memory. Close games and other heavy programs, or switch to a lighter speech model under Setup.
- **The other people stop appearing in the transcript after you switched headphones or speakers:** stop the recording and start it again, so that it follows the new ones.
- **Nothing is written down from the microphone:** check that it is not muted and that the right one is chosen on the Record page. The level bars there move when sound arrives.
- **TinyASR writes nothing down, or nonsense:** it writes one language only. Check **Meeting language** on the Record page, and add the pack of the language that is spoken under Setup.
- **Any error:** the message has **Details** to open. Copy what it says when you ask for help.

---

## For developers

The backend is plain Python (3.11 or newer, standard library only) and serves a React page on `127.0.0.1`; the models run in [llama.cpp](https://github.com/ggml-org/llama.cpp)'s `llama-server`, which the app downloads. TinyASR is the exception: it runs in `vt-tinyasr`, a small program that is built with the app (see below). The built page is checked in under `transcriber/static/`, so Node is only needed to change the UI.

```bash
python3 launcher.py --no-tray        # http://127.0.0.1:9965, Ctrl+C to stop
python3 -m unittest discover -s tests
```

The tray icon needs `pip install -r requirements-base.txt` (on Windows `requirements-windows.txt`, which also brings the recording of what the computer plays). Speaker labels need nothing installed by hand: the app builds its own Python environment for them with [uv](https://docs.astral.sh/uv/) when they are added under Setup.

| Setting | What it does |
| --- | --- |
| `--data-dir FOLDER` or `VT_DATA_DIR` | Another folder for transcripts, models and settings |
| `--port N` | Another port. A second start on the same data folder opens the running copy instead |
| `VT_LLAMA_SERVER`, `VT_FFMPEG` | Use a `llama-server` or `ffmpeg` you already have |
| `VT_TINYASR` | Use a `vt-tinyasr` built elsewhere |
| `VT_STATIC_DIR` | Serve another build of the page |
| `VT_ASSUME_NO_VC_RUNTIME=1` | Windows: act as if Microsoft's Visual C++ runtime were missing, to try the step that adds it |

### The page

```bash
cd ui
npm ci
npm run dev                       # http://127.0.0.1:5173, talks to the app on port 9965
npm run typecheck && npm test
npm run build                     # writes transcriber/static/
```

### TinyASR

TinyASR is a Rust library (Apache 2.0) and publishes no programs to download, so the app brings its own: `native/tinyasr-runner` is a small program around the library that the app starts for a recording and talks to over stdin and stdout.

```bash
python3 packaging/build_tinyasr.py   # needs git and Rust 1.85 or newer (https://rustup.rs)
```

That fetches TinyASR's source at one fixed commit, builds `vt-tinyasr` and puts it into `.build-assets/tinyasr/`, where the app run from the sources finds it. Without it the app works as before and leaves TinyASR out of Setup. The library and the model files belong together: to move to a newer TinyASR, change `SOURCE_COMMIT` in `packaging/build_tinyasr.py` and `TINYASR_REVISION` in `transcriber/catalog.py` in the same commit, and check the list of packs there against the new files.

### Building and releasing

`packaging\build-windows.ps1` builds `dist\installer\VoiceTranscriber-Setup.exe` on Windows (Python 3.12, Node 22, Rust and [Inno Setup 6](https://jrsoftware.org/isinfo.php)). With `-IncludeDiarize` the installer carries PyTorch for speaker labels itself instead of fetching it later.

The engine and PyTorch are built on Microsoft's Visual C++ runtime, which a fresh Windows does not have. The build takes that runtime's files from the Visual Studio on the build computer (`VC\Redist`, the files Microsoft lists as redistributable) and packs them into the installer unchanged; passing them on falls under the license terms of that Visual Studio. On a Windows without the runtime the app puts them beside the engine and the voice software, where only those two use them, and nobody is asked anything. A build made without Visual Studio has no such files (`-RequireVcRuntime` makes that an error): its app, like one run from the sources, asks Microsoft's own installer for the runtime, and Windows asks for permission once.

A tag `vX.Y.Z` makes GitHub Actions build the Windows installer, the Mac app and the Linux bundle and publish them as a release. Before that, each build is used the way a new user would use it, by `packaging/smoke_test.py`: a short recording written down with nothing but a TinyASR pack, then set up from nothing with real downloads, the recording written down again with speaker labels, quit. A release is only published when that worked on Windows and Linux. The version is the one line in `transcriber/__init__.py` (and `pyproject.toml`).
