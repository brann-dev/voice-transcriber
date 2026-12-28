"""On-demand local LLM runner for meeting summaries and standup notes.

Starts llama-server only when a summary is asked for (the server refuses that while a recording
runs, so the two never share the graphics card), writes, and gives the memory back at once.

A transcript that is longer than the model can read well in one go is not cut: it is read in parts,
notes are taken from each, and the summary is written from the notes.

A small model sometimes gets stuck and writes one line over and over. Two things stand in the way of
that: the engine is told to make a long word-for-word repeat unlikely, and what still comes back is
cleaned (`drop_repeats`) before it is used.
"""
from __future__ import annotations

import math
import re
from collections import Counter
from pathlib import Path
from typing import Callable

from . import catalog, engine, paths

READER_SYSTEM = (
    "You write up meeting transcripts. The transcript was made by a machine and may have small mistakes: "
    "leave out what is unclear, and invent nothing."
)

SUMMARY_PROMPT = (
    "Summarise this meeting: a few sentences on what it was about, then the decisions made, then the action "
    'items with who owns each if it was said. "Me" is the person who recorded it. "Speaker 1", '
    '"Speaker 2" and so on are the others, told apart by voice; "Them" is an unidentified speaker. '
    "Use short bullet lists."
)

# Notes of one part of a long meeting. What was decided and taken on comes first, so that it is what
# survives when the model runs out of room: asked for plain notes, a small model copies the talk line by
# line and stops long before the end of the part (tried on Qwen3.5 4B, 2026-12-28).
PART_PROMPT = (
    "This is part {part} of {parts} of the transcript of one long meeting. Look through the whole part first, "
    "then write notes of it under these headings, in this order:\n\n"
    "Decisions: what was decided or agreed, with the names, dates and amounts as they were said.\n"
    "Tasks: who took on what, and by when.\n"
    "Open questions: what was asked and not settled.\n"
    "Discussed: the subjects that came up, one short line each, with who spoke about it and the main point.\n\n"
    "Most of a meeting is talk: only what was really decided or taken on belongs under the first two headings. "
    "Write \"none\" under a heading that has nothing. Say each thing once, at most eight points under a "
    "heading, and keep them short."
)

NOTES_INTRO = "These are notes taken, part by part and in order, from the transcript of one long meeting.\n\n"

WHOLE_MEETING = (
    "\n\nThe notes cover the whole meeting. Use every part of them: what was decided or taken on in the middle "
    "or at the end counts as much as what came first. Say each thing once."
)

SMALL_CONTEXT = 8192            # a meeting of up to about twenty minutes
LARGE_CONTEXT = 16384           # about fifty minutes in one reading; longer ones are read in parts
PROMPT_ROOM = 600               # tokens kept for the instructions and the chat template
PART_TOKENS = 6000              # a part of a long meeting, about twenty minutes: a small model reads that well
PART_NOTES_TOKENS = 800

# Sampling. A long word-for-word repeat of what was just written is made unlikely (DRY, which looks at the
# last few hundred tokens only, so names and short phrases from the meeting can still be said again).
STEADY = {"temperature": 0.3, "dry_multiplier": 0.5, "dry_base": 1.75, "dry_allowed_length": 6,
          "dry_penalty_last_n": 512}
FIRM = {"temperature": 0.6, "dry_multiplier": 1.0, "dry_base": 1.75, "dry_allowed_length": 3,
        "dry_penalty_last_n": 1024, "repeat_penalty": 1.1}
STUCK = 0.3                     # more than this share of an answer thrown away as repeats: ask once more
ON_THE_PROCESSOR = ["-ngl", "0", "--device", "none"]

DEFAULT_NOTES_PROMPT = """Write the team's status notes from this standup. Answer in plain text in this shape:

*Standup, <day and month from the first line of the transcript; leave them out if it has none>*

*<name>*
• Done: <what they finished or worked on>
• Next: <what they will do next>
• Blocked: <what is in their way, or who they are waiting for>

One block for each person who gave an update, in the order they first spoke. Keep each bullet to one line, \
and omit any bullet the person did not mention. Then, only if there were any:

*Decisions*
• <one per line>

*Follow-ups*
• <who will do what, one per line>

Use the speaker labels from the transcript. Ignore lines marked "Them". Use only what was said."""


def get_notes_prompt(root: Path | None = None) -> str:
    custom = paths.notes_format_file(root)
    if custom.is_file():
        text = custom.read_text(encoding="utf-8", errors="replace").strip()
        if text:
            return text
    return DEFAULT_NOTES_PROMPT


def save_notes_prompt(text: str, root: Path | None = None) -> None:
    custom = paths.notes_format_file(root)
    cleaned = text.strip()
    if not cleaned:
        custom.unlink(missing_ok=True)
    else:
        custom.write_text(cleaned + "\n", encoding="utf-8")


def estimate_tokens(text: str) -> int:
    """A count that errs on the high side: a token is rarely shorter than three bytes of UTF-8."""
    return len(text.encode("utf-8")) // 3 + 1


def split_for_reading(text: str, parts: int) -> list[str]:
    """Cut a transcript into `parts` pieces of about equal length, between spoken lines."""
    lines = [line for line in text.splitlines() if line.strip()]
    if parts <= 1 or len(lines) <= 1:
        return [text]
    target = sum(len(line) for line in lines) / parts
    pieces: list[list[str]] = [[]]
    size = 0.0
    for line in lines:
        if size >= target and len(pieces) < parts:
            pieces.append([])
            size = 0.0
        pieces[-1].append(line)
        size += len(line)
    return ["\n\n".join(piece) for piece in pieces if piece]


_SAME_AGAIN = re.compile(r"(.{16,240}?)(?:\s*\1){2,}", re.S)
_MARKS = re.compile(r"[*_`#>]+|\([^()]*\)")
_BULLET = re.compile(r"^(?:[-•–·]|\d+[.)])\s*")


def _said(line: str) -> str:
    """What a line says, without its bullet, its marks, what is in brackets and the name or label in front."""
    text = _BULLET.sub("", _MARKS.sub("", line).strip())
    head, colon, rest = text.partition(":")
    if colon and len(head.split()) <= 3 and len(rest.split()) >= 4:
        text = rest
    return " ".join(text.lower().split())


def drop_repeats(text: str) -> str:
    """Take a stuck record out of what a model wrote.

    A phrase said three times or more in a row is kept once, and so is a line of four words or more that
    comes three times or more (the same task under one name after the other counts as the same line).
    What is said twice is left alone: two people may well have the same thing to do.
    """
    text = _SAME_AGAIN.sub(r"\1", text)
    lines = text.splitlines()
    said = [_said(line) for line in lines]
    often = {key for key, count in Counter(key for key in said if len(key.split()) >= 4).items() if count >= 3}
    seen: set[str] = set()
    kept: list[str] = []
    for line, key in zip(lines, said):
        if key in often:
            if key in seen:
                continue
            seen.add(key)
        kept.append(line)
    return re.sub(r"\n{3,}", "\n\n", "\n".join(kept)).strip()


def _ask_once(server: engine.LlamaServer, user_text: str, max_tokens: int, timeout: float,
              sampling: dict) -> tuple[str, float]:
    """One answer, cleaned, and the share of it that was thrown away as repeats."""
    payload = {
        "messages": [
            {"role": "system", "content": READER_SYSTEM},
            {"role": "user", "content": user_text},
        ],
        "max_tokens": max_tokens,
        "reasoning_effort": "none",     # a thinking model would spend the whole allowance thinking
        **sampling,
    }
    data = server.post_json("/v1/chat/completions", payload, timeout)
    choices = data.get("choices") or []
    first = choices[0] if choices and isinstance(choices[0], dict) else {}
    raw = ((first.get("message") or {}).get("content") or "").strip()
    if first.get("finish_reason") == "length" and raw.count("\n") >= 3:
        raw = raw[: raw.rindex("\n")].rstrip()      # it ran out of room in the middle of a line
    text = drop_repeats(raw)
    return text, (1 - len(text) / len(raw) if raw else 0.0)


def _ask(server: engine.LlamaServer, user_text: str, max_tokens: int, timeout: float) -> str:
    text, lost = _ask_once(server, user_text, max_tokens, timeout, STEADY)
    if lost > STUCK or not text:
        # It got stuck, or said nothing: once more, with repeats made much less likely.
        try:
            again, lost_again = _ask_once(server, user_text, max_tokens, timeout, FIRM)
        except RuntimeError:
            again, lost_again = "", 1.0
        if again and (not text or lost_again < lost):
            text = again
    if not text:
        raise RuntimeError("The summary model returned nothing. Try again, or use Copy with AI prompt.")
    return text


def notes_allowance(parts: int, room: int) -> int:
    """How many tokens the notes of one part may take, so that the notes of all parts fit one reading."""
    return max(150, min(PART_NOTES_TOKENS, room // max(parts, 1) - 20))


def _count_tokens(server: engine.LlamaServer, text: str) -> int:
    """The model's own count, or the estimate when the engine does not say."""
    try:
        tokens = server.post_json("/tokenize", {"content": text}, 60.0).get("tokens")
        if isinstance(tokens, list) and tokens:
            return len(tokens)
    except (RuntimeError, OSError, ValueError, AttributeError):
        pass
    return estimate_tokens(text)


def generate_section(
    transcript_body: str,
    prompt: str,
    model_id: str,
    *,
    root: Path | None = None,
    binary: Path | None = None,
    model_file: Path | None = None,
    max_tokens: int = 1500,
    startup_timeout: float = 180.0,
    request_timeout: float = 1800.0,
    on_status: Callable[[str], None] | None = None,
) -> str:
    """Start llama-server with the chosen local LLM, write the summary or notes, and shut it down."""
    if model_id not in catalog.MODEL_BY_ID or catalog.MODEL_BY_ID[model_id].kind != "llm":
        raise ValueError(f"Unknown summary LLM: {model_id}")
    spec = catalog.MODEL_BY_ID[model_id]
    srv_bin = Path(binary) if binary else paths.find_llama_server(root)
    if not srv_bin or not srv_bin.is_file():
        raise RuntimeError("The engine is not installed yet. Install it under Setup, step 1.")
    if model_file is None:
        found = catalog.installed_files(model_id, root)
        if not found:
            raise RuntimeError(f"{spec.name} is not downloaded yet. Download it under Setup, or use Copy with AI prompt.")
        model_file = Path(found["model_file"])

    def say(text: str) -> None:
        if on_status:
            on_status(text)

    transcript = transcript_body.strip()
    if not transcript:
        raise RuntimeError("This transcript has no lines to summarize.")
    one_reading = estimate_tokens(transcript) + max_tokens + PROMPT_ROOM
    context = SMALL_CONTEXT if one_reading <= SMALL_CONTEXT else LARGE_CONTEXT

    def engine_on(where: list[str]) -> engine.LlamaServer:
        return engine.LlamaServer(
            srv_bin,
            ["-m", str(model_file), "-np", "1", "-c", str(context), *where],
            what=spec.name.split(" (")[0],
            startup_timeout=startup_timeout,
        )

    say("Loading the summary model…")
    server = engine_on(["-ngl", "auto"])
    try:
        server.start()
    except RuntimeError as err:
        # The graphics card would not take it (its driver, or no room on it): once more on the processor.
        say("The graphics card could not be used, so this is written on the processor. That takes longer…")
        server = engine_on(ON_THE_PROCESSOR)
        try:
            server.start()
        except RuntimeError:
            raise err from None
    try:
        room = context - max_tokens - PROMPT_ROOM
        length = estimate_tokens(transcript)
        if length > room // 2:          # near the limit, or over it: the model's own count decides
            length = _count_tokens(server, transcript)
        if length <= room:
            say("Writing…")
            return _ask(server, transcript + "\n\n" + prompt, max_tokens, request_timeout)

        # Too long for one reading: notes from each part, then the summary from the notes.
        parts = split_for_reading(transcript, math.ceil(length / PART_TOKENS))
        notes_tokens = notes_allowance(len(parts), room)
        title = transcript.splitlines()[0] if transcript.startswith("#") else ""
        notes: list[str] = []
        for number, part in enumerate(parts, start=1):
            say(f"Reading part {number} of {len(parts)} of a long meeting…")
            ask = part + "\n\n" + PART_PROMPT.format(part=number, parts=len(parts))
            notes.append(f"Part {number} of {len(parts)}:\n" + _ask(server, ask, notes_tokens, request_timeout))
        say("Writing…")
        gathered = (title + "\n\n" if title else "") + NOTES_INTRO + "\n\n".join(notes)
        return _ask(server, gathered + "\n\n" + prompt + WHOLE_MEETING, max_tokens, request_timeout)
    finally:
        server.close()
