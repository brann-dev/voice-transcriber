"""Cross-platform audio capture: Windows WASAPI loopback, Linux PipeWire/Pulse, macOS, and FFmpeg files.

Every capture stream yields 16 kHz, 1-channel, signed 16-bit little-endian PCM frames
(3,200 bytes per 0.1 s tick) via a uniform AudioStream interface.
"""
from __future__ import annotations

import array
import collections
import io
import json
import queue
import re
import shutil
import subprocess
import sys
import threading
from pathlib import Path
from typing import Any

from . import asr, paths

RATE = 16000
FRAME_SAMPLES = RATE // 10          # 1,600 samples = 0.1 s
FRAME_BYTES = FRAME_SAMPLES * 2     # 3,200 bytes

# PortAudio (Windows) may be started, asked and ended by one thread at a time, and PyAudioWPatch does
# not see to that itself: the page asks for the devices while a meeting opens or closes its streams.
_PORTAUDIO = threading.RLock()

NO_SOUND_PACKAGE = (
    "Sound cannot be recorded on this computer yet, because a part of Voice Transcriber is missing. "
    "Install the app again with its installer. (When it is run from source: pip install -r requirements-windows.txt)"
)
NO_SOUND_TOOLS = (
    "The computer's sound cannot be recorded on this computer yet, because the system's sound tools are missing. "
    'Install the package "pulseaudio-utils" (on Arch Linux "libpulse"), then start Voice Transcriber again.'
)
NO_FFMPEG_ON_MAC = (
    "Sound cannot be recorded on this Mac yet, because FFmpeg is missing. Open Setup to see how to add it, "
    "then start Voice Transcriber again."
)
DEVICES_UNKNOWN = (
    "The microphones and speakers of this computer could not be listed just now. The ones your system normally "
    'uses can usually still be recorded. To see the list, press "Look for devices again".'
)
MIC_REFUSED = (
    "The microphone could not be opened. Check Windows Settings > Privacy & security > Microphone, "
    "and allow desktop apps to use it."
)
SPEAKERS_REFUSED = (
    "The computer's sound could not be recorded. Check that speakers or headphones are connected and "
    "switched on, then try again."
)


def downsample_to_16k_mono(pcm: bytes, src_rate: int, channels: int) -> bytes:
    """Convert signed 16-bit interleaved PCM at any sample rate/channel count to 16 kHz mono."""
    if not pcm:
        return b""
    ch = max(1, int(channels))
    trimmed_len = len(pcm) - (len(pcm) % (2 * ch))
    if trimmed_len <= 0:
        return b""

    # Fast vectorized path when numpy is installed (e.g. with diarization).
    try:
        import numpy as np  # type: ignore[import-not-found]
        arr = np.frombuffer(pcm[:trimmed_len], dtype=np.int16).astype(np.float32)
        if ch == 2:
            mono_f = arr.reshape(-1, 2).mean(axis=1)
        elif ch > 2:
            # Surround headsets often send speech only on front L/R or center; average active channels only.
            grid = arr.reshape(-1, ch)
            active = np.abs(grid).mean(axis=0) > 10.0
            mono_f = grid[:, active].mean(axis=1) if active.any() else grid[:, :2].mean(axis=1)
        else:
            mono_f = arr
        if src_rate == RATE or len(mono_f) < 2:
            return np.clip(mono_f, -32768, 32767).astype(np.int16).tobytes()
        if src_rate > RATE and src_rate % RATE == 0:
            factor = src_rate // RATE
            usable = (len(mono_f) // factor) * factor
            if usable >= factor:
                down = mono_f[:usable].reshape(-1, factor).mean(axis=1)
                return np.clip(down, -32768, 32767).astype(np.int16).tobytes()
        out_len = max(1, int(len(mono_f) * RATE / float(src_rate)))
        x_old = np.linspace(0.0, 1.0, len(mono_f), endpoint=False)
        x_new = np.linspace(0.0, 1.0, out_len, endpoint=False)
        return np.clip(np.interp(x_new, x_old, mono_f), -32768, 32767).astype(np.int16).tobytes()
    except ImportError:
        pass

    samples = array.array("h")
    samples.frombytes(pcm[:trimmed_len])
    if ch == 2:
        left, right = samples[0::2], samples[1::2]
        mono = array.array("h", ((a + b) >> 1 for a, b in zip(left, right)))
    elif ch > 2:
        # Use front L/R channels (or average) cheaply without inner-slice allocations.
        left, right = samples[0::ch], samples[1::ch]
        mono = array.array("h", ((a + b) >> 1 for a, b in zip(left, right)))
    else:
        mono = samples

    if src_rate == RATE or len(mono) < 2:
        return mono.tobytes()
    if src_rate > RATE and src_rate % RATE == 0:
        # The mean of each group of samples, as above: taking every third sample alone would fold
        # the high sounds down into the range of speech.
        step = src_rate // RATE
        usable = len(mono) // step * step
        if usable >= step:
            columns = [mono[k:usable:step] for k in range(step)]
            return array.array("h", (sum(group) // step for group in zip(*columns))).tobytes()
        return mono[::step].tobytes()

    ratio = src_rate / float(RATE)
    out_len = max(1, int(len(mono) / ratio))
    out = array.array("h", [0] * out_len)
    last = len(mono) - 1
    for i in range(out_len):
        pos = i * ratio
        lo = int(pos)
        if lo >= last:
            out[i] = mono[last]
        else:
            frac = pos - lo
            out[i] = int(mono[lo] * (1.0 - frac) + mono[lo + 1] * frac)
    return out.tobytes()


def parse_pactl_sources(stdout: str) -> dict[str, list[dict[str, str]]]:
    """Parse `pactl list short sources` into mic and speaker-monitor dropdown entries."""
    mics: list[dict[str, str]] = []
    speakers: list[dict[str, str]] = []
    for row in stdout.splitlines():
        cols = row.split("\t")
        if len(cols) < 2:
            continue
        name = cols[1].strip()
        if not name:
            continue
        item = {"id": name, "label": name}
        if name.endswith(".monitor"):
            speakers.append(item)
        else:
            mics.append(item)
    return {"mics": mics, "speakers": speakers}


def parse_pactl_json(stdout: str) -> dict[str, list[dict[str, str]]]:
    """Parse `pactl -f json list sources`: the same lists, with the names a person knows the devices by."""
    mics: list[dict[str, str]] = []
    speakers: list[dict[str, str]] = []
    for source in json.loads(stdout):
        name = str(source.get("name") or "").strip()
        if not name:
            continue
        described = str(source.get("description") or name).strip()
        monitor = name.endswith(".monitor") or (source.get("properties") or {}).get("device.class") == "monitor"
        if monitor:
            speakers.append({"id": name, "label": re.sub(r"^Monitor of ", "", described)})
        else:
            mics.append({"id": name, "label": described})
    return {"mics": mics, "speakers": speakers}


# A Mac has no way to record what it plays; these free or paid helpers add a device that does.
LOOPBACK_NAMES = ("blackhole", "loopback", "soundflower", "vb-cable", "background music")


def looks_like_loopback(name: str) -> bool:
    return any(hint in name.lower() for hint in LOOPBACK_NAMES)


def parse_avfoundation_devices(stderr: str) -> dict[str, list[dict[str, str]]]:
    """Parse `ffmpeg -f avfoundation -list_devices true -i ""` audio devices on macOS.

    Microphones are the ordinary inputs; "speakers" are the loopback devices, the only ones that
    carry the computer's own sound. With none installed that list is empty.
    """
    found: list[dict[str, str]] = []
    in_audio = False
    for line in stderr.splitlines():
        if "AVFoundation audio devices" in line:
            in_audio = True
            continue
        if "AVFoundation video devices" in line:
            in_audio = False
            continue
        if in_audio:
            match = re.search(r"\[(\d+)\]\s+(.+)$", line)
            if match:
                found.append({"id": match.group(1), "label": match.group(2).strip()})
    return {
        "mics": [dev for dev in found if not looks_like_loopback(dev["label"])],
        "speakers": [dev for dev in found if looks_like_loopback(dev["label"])],
    }


def list_audio_devices(root: Path | None = None) -> dict[str, Any]:
    """Return available microphones and speaker loopback devices for the current OS.

    Never raises: the page asks for this together with everything else it shows.
    """
    try:
        if sys.platform == "win32":
            return _list_windows_wasapi_devices()
        if sys.platform == "darwin":
            return _list_macos_devices(root)
        return _list_linux_devices()
    except Exception:
        return {"mics": [], "speakers": [], "note": DEVICES_UNKNOWN}


def _list_windows_wasapi_devices() -> dict[str, Any]:
    try:
        import pyaudiowpatch as pyaudio  # type: ignore[import-not-found]
    except ImportError:
        return {"mics": [], "speakers": [], "note": NO_SOUND_PACKAGE}
    mics: list[dict[str, str]] = []
    speakers: list[dict[str, str]] = []
    with _PORTAUDIO:
        pa = pyaudio.PyAudio()
        try:
            try:
                wasapi = pa.get_host_api_info_by_type(pyaudio.paWASAPI)
                wasapi_idx = wasapi["index"]
            except OSError:
                wasapi_idx = None

            for idx in range(pa.get_device_count()):
                info = pa.get_device_info_by_index(idx)
                if wasapi_idx is not None and info.get("hostApi") != wasapi_idx:
                    continue
                if int(info.get("maxInputChannels", 0)) <= 0:
                    continue
                # The name is the id: a device's number changes whenever something is plugged in or out.
                name = str(info.get("name", f"Device {idx}"))
                if info.get("isLoopbackDevice"):
                    speakers.append({"id": name, "label": name.replace(" [Loopback]", "")})
                else:
                    mics.append({"id": name, "label": name})
        finally:
            pa.terminate()
    return {"mics": mics, "speakers": speakers, "note": ""}


def _list_linux_devices() -> dict[str, Any]:
    if not shutil.which("pactl"):
        return {"mics": [], "speakers": [], "note": NO_SOUND_TOOLS}
    try:
        try:
            described = subprocess.run(["pactl", "-f", "json", "list", "sources"], capture_output=True, text=True, timeout=5)
            parsed = parse_pactl_json(described.stdout)
            if parsed["mics"] or parsed["speakers"]:
                return {**parsed, "note": ""}
        except (ValueError, AttributeError, TypeError):
            pass                        # an older pactl without JSON: the short list has the ids at least
        done = subprocess.run(["pactl", "list", "short", "sources"], capture_output=True, text=True, timeout=5)
        parsed = parse_pactl_sources(done.stdout)
        return {**parsed, "note": ""}
    except (OSError, subprocess.SubprocessError):
        return {"mics": [], "speakers": [], "note": DEVICES_UNKNOWN}


MAC_NO_LOOPBACK = (
    "A Mac cannot record its own sound without a helper such as BlackHole (free). Until one is installed, "
    'choose "My microphone only".'
)


def _list_macos_devices(root: Path | None = None) -> dict[str, Any]:
    ff = paths.find_ffmpeg(root)
    if not ff:
        return {"mics": [], "speakers": [], "note": NO_FFMPEG_ON_MAC}
    try:
        done = subprocess.run(
            [str(ff), "-f", "avfoundation", "-list_devices", "true", "-i", ""],
            capture_output=True, text=True, timeout=5,
        )
        parsed = parse_avfoundation_devices(done.stderr)
        note = "" if parsed["speakers"] else MAC_NO_LOOPBACK
        return {**parsed, "note": note}
    except (OSError, subprocess.SubprocessError):
        return {"mics": [], "speakers": [], "note": DEVICES_UNKNOWN}


class AudioStream:
    """Uniform non-blocking 16 kHz mono PCM16 byte reader."""

    note = ""       # something the user should know about how it was opened (a fallback device)

    def read(self, timeout: float = 0.3) -> bytes | None:
        """Return PCM bytes, b'' on timeout (still live), or None on EOF/stopped."""
        raise NotImplementedError

    def close(self) -> None:
        raise NotImplementedError

    def ended(self) -> tuple[int, str]:
        """How the sound came to its end by itself: a program's exit code, and its last error lines."""
        return 0, ""


class SubprocessAudioStream(AudioStream):
    """Reads raw 16 kHz mono PCM16 from a subprocess stdout (parecord or ffmpeg)."""

    def __init__(self, command: list[str]):
        kwargs: dict[str, Any] = {
            "stdin": subprocess.DEVNULL,
            "stdout": subprocess.PIPE,
            "stderr": subprocess.PIPE,
            "bufsize": 0,
        }
        if sys.platform == "win32":
            kwargs["creationflags"] = asr.CREATE_NO_WINDOW
        else:
            kwargs["start_new_session"] = True
        self._proc = subprocess.Popen(command, **kwargs)
        self._queue: queue.Queue[bytes | None] = queue.Queue(maxsize=256)
        self._closed = False
        self._said: collections.deque[str] = collections.deque(maxlen=8)    # the program's last error lines
        self._reader = threading.Thread(target=self._pump, daemon=True)
        self._reader.start()
        self._errors = threading.Thread(target=self._listen_for_errors, daemon=True)
        self._errors.start()

    def _pump(self) -> None:
        assert self._proc.stdout is not None
        try:
            while not self._closed:
                chunk = self._proc.stdout.read(32768)
                if not chunk:
                    break
                self._hand_on(chunk)
        except OSError:
            pass
        finally:
            try:
                self._proc.stdout.close()
            except OSError:
                pass
            self._hand_on(None)

    def _hand_on(self, chunk: bytes | None) -> None:
        """Wait for room in the queue, but not after close(): nobody reads it any more."""
        while not self._closed:
            try:
                self._queue.put(chunk, timeout=0.2)
                return
            except queue.Full:
                continue

    def _listen_for_errors(self) -> None:
        assert self._proc.stderr is not None
        try:
            # Buffered: a damaged file can make FFmpeg complain thousands of times.
            with io.BufferedReader(self._proc.stderr) as pipe:      # type: ignore[type-var]
                for raw in pipe:
                    line = raw.decode("utf-8", errors="replace").strip()
                    if line:
                        self._said.append(line[:300])
        except (OSError, ValueError):
            pass

    def read(self, timeout: float = 0.3) -> bytes | None:
        try:
            return self._queue.get(timeout=timeout)
        except queue.Empty:
            return None if self._closed else b""

    def ended(self) -> tuple[int, str]:
        try:
            code = self._proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            code = 0
        self._errors.join(timeout=2)
        return code, "\n".join(self._said)

    def close(self) -> None:
        self._closed = True
        if self._proc.poll() is None:
            try:
                self._proc.terminate()
                self._proc.wait(timeout=3)
            except (subprocess.TimeoutExpired, OSError):
                try:
                    self._proc.kill()
                    self._proc.wait(timeout=2)
                except (subprocess.TimeoutExpired, OSError):
                    pass


class WasapiAudioStream(AudioStream):
    """Windows WASAPI mic or loopback capture using PyAudioWPatch (zero virtual audio cable)."""

    def __init__(self, *, loopback: bool, device_id: str = ""):
        try:
            import pyaudiowpatch as pyaudio  # type: ignore[import-not-found]
        except ImportError as err:
            raise RuntimeError(NO_SOUND_PACKAGE) from err

        self._queue: queue.Queue[bytes | None] = queue.Queue(maxsize=256)
        self._closed = False
        try:
            with _PORTAUDIO:
                self._pa = pyaudio.PyAudio()
                try:
                    self._open(pyaudio, loopback, device_id)
                except Exception:
                    self._pa.terminate()
                    raise
        except RuntimeError:            # said in plain words already
            raise
        except Exception as err:        # PortAudio's own: a number and "Unanticipated host error"
            plain = SPEAKERS_REFUSED if loopback else MIC_REFUSED
            raise RuntimeError(f"{plain}\n\nDetails:\n{str(err) or err.__class__.__name__}") from err

    def _open(self, pyaudio: Any, loopback: bool, device_id: str) -> None:
        dev = self._named_device(pyaudio, device_id, loopback) if device_id else None
        if device_id and dev is None:
            self.note = ("The chosen " + ("computer audio device" if loopback else "microphone")
                         + " was not found, so the default one is used.")
        if dev is not None:
            pass
        elif loopback:
            wasapi = self._pa.get_host_api_info_by_type(pyaudio.paWASAPI)
            default_out = self._pa.get_device_info_by_index(wasapi["defaultOutputDevice"])
            if not default_out.get("isLoopbackDevice"):
                dev = None
                for candidate in self._pa.get_loopback_device_info_generator():
                    if default_out["name"] in candidate["name"]:
                        dev = candidate
                        break
                if dev is None:
                    dev = next(self._pa.get_loopback_device_info_generator(), None)
            else:
                dev = default_out
            if dev is None:
                raise RuntimeError("No speakers or headphones were found whose sound could be recorded. Connect them, "
                                   'or choose "My microphone only".')
        else:
            wasapi = self._pa.get_host_api_info_by_type(pyaudio.paWASAPI)
            if int(wasapi.get("defaultInputDevice", -1)) < 0:
                raise RuntimeError('No microphone was found. Plug one in, or choose "Meeting audio only".')
            dev = self._pa.get_device_info_by_index(wasapi["defaultInputDevice"])

        self._src_rate = int(dev["defaultSampleRate"])
        # WASAPI loopback often requires the device's native channel count (e.g. 6/8 on surround headsets).
        native_ch = int(dev.get("maxInputChannels") or 0)
        self._channels = native_ch if native_ch > 0 else (2 if loopback else 1)

        def callback(in_data: bytes, _frame_count: int, _time_info: Any, _status: Any) -> tuple[None, int]:
            # Keep the real-time audio callback O(1); resample on the reader thread instead.
            if not self._closed:
                try:
                    self._queue.put_nowait(in_data)
                except queue.Full:
                    pass
            return None, pyaudio.paContinue

        self._stream = self._pa.open(
            format=pyaudio.paInt16,
            channels=self._channels,
            rate=self._src_rate,
            input=True,
            input_device_index=int(dev["index"]),
            frames_per_buffer=max(512, self._src_rate // 10),
            stream_callback=callback,
        )
        self._stream.start_stream()

    def _named_device(self, pyaudio: Any, device_id: str, loopback: bool) -> dict[str, Any] | None:
        """The device of that name (or, from older settings, that number), if it is still there."""
        try:
            wasapi_idx = self._pa.get_host_api_info_by_type(pyaudio.paWASAPI)["index"]
        except OSError:
            wasapi_idx = None
        for idx in range(self._pa.get_device_count()):
            info = self._pa.get_device_info_by_index(idx)
            if wasapi_idx is not None and info.get("hostApi") != wasapi_idx:
                continue
            if int(info.get("maxInputChannels", 0)) <= 0 or bool(info.get("isLoopbackDevice")) != loopback:
                continue
            if str(info.get("name")) == device_id or (device_id.isdigit() and int(device_id) == idx):
                return info
        return None

    def read(self, timeout: float = 0.3) -> bytes | None:
        try:
            raw = self._queue.get(timeout=timeout)
        except queue.Empty:
            # Silence is normal (Windows sends nothing while nothing plays); a stream that has
            # stopped by itself is a device that was unplugged or switched off.
            with _PORTAUDIO:
                if self._closed:
                    return None
                try:
                    return b"" if self._stream.is_active() else None
                except OSError:
                    return None
        if raw is None:
            return None
        return downsample_to_16k_mono(raw, self._src_rate, self._channels)

    def close(self) -> None:
        with _PORTAUDIO:
            if self._closed:
                return
            self._closed = True
            try:
                self._stream.stop_stream()
                self._stream.close()
            except OSError:
                pass
            try:
                self._pa.terminate()
            except OSError:
                pass
        try:
            self._queue.put_nowait(None)
        except queue.Full:
            pass


def open_live_stream(role: str, device_id: str = "", root: Path | None = None) -> AudioStream:
    """Open a live capture stream for role='mic' or role='speakers'."""
    loopback = role == "speakers"
    if sys.platform == "win32":
        return WasapiAudioStream(loopback=loopback, device_id=device_id)
    if sys.platform == "darwin":
        ff = paths.find_ffmpeg(root)
        if not ff:
            raise RuntimeError(NO_FFMPEG_ON_MAC)
        dev = device_id or default_macos_device(_list_macos_devices(root), loopback)
        return SubprocessAudioStream([
            str(ff), "-v", "error", "-nostdin", "-f", "avfoundation", "-i", f":{dev}",
            "-f", "s16le", "-ar", str(RATE), "-ac", "1", "-",
        ])
    if not shutil.which("parecord"):
        raise RuntimeError(NO_SOUND_TOOLS)
    source = device_id or ("@DEFAULT_MONITOR@" if loopback else "@DEFAULT_SOURCE@")
    return SubprocessAudioStream([
        "parecord", f"--device={source}", "--raw", "--format=s16le", f"--rate={RATE}",
        "--channels=1", "--latency-msec=100", "--client-name=voice-transcriber", f"--stream-name={role}",
    ])


def default_macos_device(devices: dict[str, Any], loopback: bool) -> str:
    """The device to record from when none was chosen: never the microphone for the computer's sound."""
    if loopback:
        if not devices.get("speakers"):
            raise RuntimeError(MAC_NO_LOOPBACK)
        return str(devices["speakers"][0]["id"])
    return str(devices["mics"][0]["id"]) if devices.get("mics") else "0"


def probe_length(path: str | Path, root: Path | None = None) -> tuple[float, bool]:
    """How long a recording is, in seconds (0 when FFmpeg cannot say), and whether the file itself says so.

    Some files carry no length (MP3 without a header, AAC): FFmpeg then guesses from the size, and
    the guess can be far off.
    """
    ff = paths.find_ffmpeg(root)
    if not ff:
        return 0.0, False
    kwargs: dict[str, Any] = {"stdin": subprocess.DEVNULL, "capture_output": True, "text": True,
                              "errors": "replace", "timeout": 20}
    if sys.platform == "win32":
        kwargs["creationflags"] = asr.CREATE_NO_WINDOW
    try:
        done = subprocess.run([str(ff), "-hide_banner", "-i", str(path)], **kwargs)
    except (OSError, subprocess.SubprocessError):
        return 0.0, False
    said = done.stderr or ""
    match = re.search(r"Duration:\s*(\d+):(\d\d):(\d\d(?:\.\d+)?)", said)
    if not match:
        return 0.0, False
    seconds = int(match.group(1)) * 3600 + int(match.group(2)) * 60 + float(match.group(3))
    return seconds, "Estimating duration from bitrate" not in said


def open_file_stream(path: str | Path, root: Path | None = None) -> AudioStream:
    """Decode any audio/video file via FFmpeg into a 16 kHz mono PCM16 stream."""
    ff = paths.find_ffmpeg(root)
    if not ff:
        raise RuntimeError("Reading a recording needs FFmpeg, which is not installed yet. Add it under Setup.")
    return SubprocessAudioStream([
        str(ff), "-v", "error", "-nostdin", "-i", str(path),
        "-f", "s16le", "-ar", str(RATE), "-ac", "1", "-",
    ])
