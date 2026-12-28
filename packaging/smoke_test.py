#!/usr/bin/env python3
"""A new user's first hour, against a copy of the app that is already running.

Used by the release workflow on the built app of each system, where nobody can click: quick setup
from nothing (the engine, FFmpeg, the speech model, speaker labels, all really downloaded), then a
short recording dropped on the page and written down, then Quit. Needs only Python's own library.

    python packaging/smoke_test.py --port 9977 --audio sample.mp3 --expect moon
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


class Failed(Exception):
    pass


class App:
    def __init__(self, port: int):
        self.base = f"http://127.0.0.1:{port}"
        self.started = time.monotonic()

    def say(self, *parts: object) -> None:
        print(f"[{time.monotonic() - self.started:6.1f}s]", *parts, flush=True)

    def call(self, path: str, body: object = None, raw: bytes | None = None, headers: dict[str, str] | None = None,
             timeout: float = 120.0) -> dict:
        data = raw if raw is not None else (json.dumps(body).encode("utf-8") if body is not None else None)
        req = urllib.request.Request(self.base + path, data=data,
                                     headers={"X-VT": "1", "Content-Type": "application/json", **(headers or {})})
        try:
            with OPENER.open(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as err:
            text = err.read().decode("utf-8", errors="replace")
            raise Failed(f"{path} answered {err.code}: {text[:2000]}") from err

    def wait_until_up(self, seconds: float) -> None:
        deadline = time.monotonic() + seconds
        while time.monotonic() < deadline:
            try:
                with OPENER.open(self.base + "/api/ping", timeout=3) as resp:
                    answer = json.loads(resp.read().decode("utf-8"))
                if answer.get("app") == "voice-transcriber":
                    self.say("the app answers, version", answer.get("version"))
                    return
            except (OSError, ValueError):
                time.sleep(1)
        raise Failed(f"The app did not answer on {self.base} within {seconds:.0f} seconds.")

    def wait_until_gone(self, seconds: float) -> bool:
        deadline = time.monotonic() + seconds
        while time.monotonic() < deadline:
            try:
                OPENER.open(self.base + "/api/ping", timeout=2).close()
                time.sleep(0.5)
            except (OSError, ValueError):
                return True
        return False


def quick_setup(app: App, minutes: float) -> dict:
    state = app.call("/api/state")
    hw = state["hardware"]
    app.say("computer:", hw["os"], hw["platform_tag"], "| backend", hw["backend"], "| tier", hw["tier"],
            "| memory", f"{hw['ram_gb']:.0f} GB")
    plan = state["quick_setup"]
    for item in plan["items"]:
        app.say("  needs:" if not item["done"] else "  has:  ", item["label"], f"({item['size_gb']} GB)", item["target"])
    if not state["can_quit"]:
        raise Failed("The app says it cannot be quit from the page.")

    started = app.call("/api/setup/quick", {"include": []})
    if plan["ready"] and not started["active"]:
        app.say("everything is installed already")
        return state
    app.say("setup started:", started["batch_total"], "jobs")
    deadline = time.monotonic() + minutes * 60
    last = ""
    while True:
        snap = app.call("/api/state")["download"]
        step = min(snap["batch_done"] + 1, snap["batch_total"])
        line = f"step {step}/{snap['batch_total']} {snap['label']} | {snap['phase']} | {snap['message']}"
        if line != last:
            last = line
            app.say("  " + line)
        if not snap["active"]:
            break
        if time.monotonic() > deadline:
            raise Failed(f"Setup was not finished after {minutes:.0f} minutes; last: {line}")
        time.sleep(2)
    if snap["phase"] != "done":
        raise Failed(f"Setup ended as {snap['phase']}: {snap['message']}\n{snap['error']}")

    state = app.call("/api/state")
    if not state["quick_setup"]["ready"]:
        raise Failed(f"Setup finished, yet the app does not call itself ready: {state['quick_setup']['items']}")
    hw = state["hardware"]
    app.say("engine:", hw["llama_server"])
    app.say("ffmpeg:", hw["ffmpeg"] or "(none)")
    app.say("speaker labels run in:", hw["diarize_runtime"])
    return state


def transcribe(app: App, audio: str, expect: str, minutes: float, model: str) -> None:
    with open(audio, "rb") as handle:
        recording = handle.read()
    query = urllib.parse.urlencode({"asr_model": model, "diarize": "1", "clean_mode": "0"})
    started = app.call(f"/api/session/upload?{query}", raw=recording,
                       headers={"X-VT-Filename": "smoke%20test.mp3", "Content-Type": "application/octet-stream"})
    app.say("recording taken in:", started["about"])
    deadline = time.monotonic() + minutes * 60
    seen = 0
    while True:
        live = app.call("/api/state")["live"]
        for message in live["messages"][seen:]:
            app.say("  app:", message)
        seen = len(live["messages"])
        if live["phase"] in ("done", "error"):
            break
        if time.monotonic() > deadline:
            raise Failed(f"The recording was not written down after {minutes:.0f} minutes (phase {live['phase']}).")
        time.sleep(1)
    if live["phase"] != "done" or live["error"]:
        raise Failed(f"Transcription ended as {live['phase']}: {live['error']}")
    for line in live["lines"]:
        app.say(f"  [{line['time']}] {line['who']}: {line['text']}")
    text = " ".join(line["text"] for line in live["lines"]).lower()
    if not live["lines"] or (expect and expect.lower() not in text):
        raise Failed(f"The transcript does not hold the expected word {expect!r}.")
    if any("unavailable" in message.lower() for message in live["messages"]):
        raise Failed("Speaker labels did not run.")
    if not all(line["who"].startswith("Speaker ") for line in live["lines"]):
        raise Failed(f"The lines carry no speaker labels: {[line['who'] for line in live['lines']]}")
    meetings = app.call("/api/meetings")
    if len(meetings) != 1 or meetings[0]["lines"] != len(live["lines"]):
        raise Failed(f"The transcript was not saved as one meeting: {meetings}")
    app.say("saved as", meetings[0]["file"])


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--audio", default="", help="a short recording of speech to transcribe")
    parser.add_argument("--expect", default="", help="a word the transcript must contain")
    parser.add_argument("--setup-minutes", type=float, default=30.0)
    parser.add_argument("--no-quit", action="store_true")
    args = parser.parse_args()

    app = App(args.port)
    try:
        app.wait_until_up(90)
        state = quick_setup(app, args.setup_minutes)
        if not args.audio:
            app.say("no recording given: transcription not tried")
        elif not state["hardware"]["ffmpeg"]:
            app.say("no FFmpeg on this computer: transcription not tried")
        else:
            model = next(item["target"].split(":", 1)[1] for item in state["quick_setup"]["items"]
                         if item["target"].startswith("model:") and "diar" not in item["target"])
            transcribe(app, args.audio, args.expect, 15.0, model)
        if not args.no_quit:
            app.call("/api/quit", {})
            if not app.wait_until_gone(60):
                raise Failed("The app was asked to quit and is still answering a minute later.")
            app.say("the app has quit")
    except Failed as err:
        app.say("FAILED:", err)
        return 1
    app.say("all good")
    return 0


if __name__ == "__main__":
    sys.exit(main())
