"""Cross-platform audio capture: Windows WASAPI loopback, Linux PipeWire/Pulse, macOS, and FFmpeg files.

Every capture stream yields 16 kHz, 1-channel, signed 16-bit little-endian PCM frames
(3,200 bytes per 0.1 s tick) via a uniform AudioStream interface.
"""
from __future__ import annotations

import array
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
        step = src_rate // RATE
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


def parse_avfoundation_devices(stderr: str) -> dict[str, list[dict[str, str]]]:
    """Parse `ffmpeg -f avfoundation -list_devices true -i ""` audio devices on macOS."""
    mics: list[dict[str, str]] = []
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
                mics.append({"id": match.group(1), "label": match.group(2).strip()})
    return {"mics": mics, "speakers": list(mics)}


def list_audio_devices(root: Path | None = None) -> dict[str, Any]:
    """Return available microphones and speaker loopback devices for the current OS."""
    if sys.platform == "win32":
        return _list_windows_wasapi_devices()
    if sys.platform == "darwin":
        return _list_macos_devices(root)
    return _list_linux_devices()


def _list_windows_wasapi_devices() -> dict[str, Any]:
    try:
        import pyaudiowpatch as pyaudio  # type: ignore[import-not-found]
    except ImportError:
        return {
            "mics": [],
            "speakers": [],
            "note": "PyAudioWPatch is not installed yet (pip install PyAudioWPatch for Windows WASAPI loopback).",
        }
    mics: list[dict[str, str]] = []
    speakers: list[dict[str, str]] = []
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
            name = str(info.get("name", f"Device {idx}"))
            entry = {"id": str(idx), "label": name}
            if info.get("isLoopbackDevice"):
                speakers.append(entry)
            else:
                mics.append(entry)
    finally:
        pa.terminate()
    return {"mics": mics, "speakers": speakers, "note": ""}


def _list_linux_devices() -> dict[str, Any]:
    if not shutil.which("pactl"):
        return {"mics": [], "speakers": [], "note": "pactl (PipeWire / PulseAudio) not found on PATH."}
    try:
        done = subprocess.run(["pactl", "list", "short", "sources"], capture_output=True, text=True, timeout=5)
        parsed = parse_pactl_sources(done.stdout)
        return {**parsed, "note": ""}
    except (OSError, subprocess.SubprocessError) as err:
        return {"mics": [], "speakers": [], "note": str(err)}


def _list_macos_devices(root: Path | None = None) -> dict[str, Any]:
    ff = paths.find_ffmpeg(root)
    if not ff:
        return {"mics": [], "speakers": [], "note": "Install ffmpeg (`brew install ffmpeg`) to list macOS audio devices."}
    try:
        done = subprocess.run(
            [str(ff), "-f", "avfoundation", "-list_devices", "true", "-i", ""],
            capture_output=True, text=True, timeout=5,
        )
        parsed = parse_avfoundation_devices(done.stderr)
        return {
            **parsed,
            "note": "For macOS system audio, pick a virtual loopback input (e.g. BlackHole 2ch) or record your mic.",
        }
    except (OSError, subprocess.SubprocessError) as err:
        return {"mics": [], "speakers": [], "note": str(err)}


class AudioStream:
    """Uniform non-blocking 16 kHz mono PCM16 byte reader."""

    def read(self, timeout: float = 0.3) -> bytes | None:
        """Return PCM bytes, b'' on timeout (still live), or None on EOF/stopped."""
        raise NotImplementedError

    def close(self) -> None:
        raise NotImplementedError

    @property
    def returncode(self) -> int | None:
        return 0


class SubprocessAudioStream(AudioStream):
    """Reads raw 16 kHz mono PCM16 from a subprocess stdout (parecord or ffmpeg)."""

    def __init__(self, command: list[str]):
        kwargs: dict[str, Any] = {
            "stdin": subprocess.DEVNULL,
            "stdout": subprocess.PIPE,
            "stderr": subprocess.DEVNULL,
            "bufsize": 0,
        }
        if sys.platform == "win32":
            kwargs["creationflags"] = asr.CREATE_NO_WINDOW
        else:
            kwargs["start_new_session"] = True
        self._proc = subprocess.Popen(command, **kwargs)
        self._queue: queue.Queue[bytes | None] = queue.Queue(maxsize=256)
        self._closed = False
        threading.Thread(target=self._pump, daemon=True).start()

    def _pump(self) -> None:
        assert self._proc.stdout is not None
        try:
            while not self._closed:
                chunk = self._proc.stdout.read(32768)
                if not chunk:
                    break
                self._queue.put(chunk)
        except OSError:
            pass
        finally:
            try:
                self._proc.stdout.close()
            except OSError:
                pass
            self._queue.put(None)

    def read(self, timeout: float = 0.3) -> bytes | None:
        try:
            return self._queue.get(timeout=timeout)
        except queue.Empty:
            return b""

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

    @property
    def returncode(self) -> int | None:
        return self._proc.poll()


class WasapiAudioStream(AudioStream):
    """Windows WASAPI mic or loopback capture using PyAudioWPatch (zero virtual audio cable)."""

    def __init__(self, *, loopback: bool, device_id: str = ""):
        try:
            import pyaudiowpatch as pyaudio  # type: ignore[import-not-found]
        except ImportError as err:
            raise RuntimeError("PyAudioWPatch is required for Windows live recording (pip install PyAudioWPatch).") from err

        self._pa = pyaudio.PyAudio()
        try:
            if device_id and device_id.isdigit():
                dev = self._pa.get_device_info_by_index(int(device_id))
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
                    raise RuntimeError("No Windows WASAPI speaker loopback device found.")
            else:
                wasapi = self._pa.get_host_api_info_by_type(pyaudio.paWASAPI)
                dev = self._pa.get_device_info_by_index(wasapi["defaultInputDevice"])

            self._src_rate = int(dev["defaultSampleRate"])
            # WASAPI loopback often requires the device's native channel count (e.g. 6/8 on surround headsets).
            native_ch = int(dev.get("maxInputChannels") or 0)
            self._channels = native_ch if native_ch > 0 else (2 if loopback else 1)
            self._queue: queue.Queue[bytes | None] = queue.Queue(maxsize=256)
            self._closed = False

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
        except Exception:
            self._pa.terminate()
            raise

    def read(self, timeout: float = 0.3) -> bytes | None:
        try:
            raw = self._queue.get(timeout=timeout)
        except queue.Empty:
            return None if self._closed else b""
        if raw is None:
            return None
        return downsample_to_16k_mono(raw, self._src_rate, self._channels)

    def close(self) -> None:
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
            raise RuntimeError("FFmpeg is required for macOS audio capture (`brew install ffmpeg`).")
        dev = device_id or "0"
        return SubprocessAudioStream([
            str(ff), "-v", "error", "-nostdin", "-f", "avfoundation", "-i", f":{dev}",
            "-f", "s16le", "-ar", str(RATE), "-ac", "1", "-",
        ])
    if not shutil.which("parecord"):
        raise RuntimeError("parecord (PulseAudio / PipeWire) is required for live recording on Linux.")
    source = device_id or ("@DEFAULT_MONITOR@" if loopback else "@DEFAULT_SOURCE@")
    return SubprocessAudioStream([
        "parecord", f"--device={source}", "--raw", "--format=s16le", f"--rate={RATE}",
        "--channels=1", "--latency-msec=100", "--client-name=voice-transcriber", f"--stream-name={role}",
    ])


def open_file_stream(path: str | Path, root: Path | None = None) -> AudioStream:
    """Decode any audio/video file via FFmpeg into a 16 kHz mono PCM16 stream."""
    ff = paths.find_ffmpeg(root)
    if not ff:
        raise RuntimeError("FFmpeg is not installed yet. Install it on the Models & Setup tab.")
    return SubprocessAudioStream([
        str(ff), "-v", "error", "-nostdin", "-i", str(path),
        "-f", "s16le", "-ar", str(RATE), "-ac", "1", "-",
    ])
