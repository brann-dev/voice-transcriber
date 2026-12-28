"""Standalone CPU worker for NVIDIA Nemotron 3 Diarization (invoked by diarize.py).

Reads raw 16 kHz, 1-channel, signed 16-bit PCM on stdin.
Prints "ready" once loaded, then lines of digits (0 = silence, 1..8 = speaker ID) per 0.01 s frame.
"""
from __future__ import annotations

import os
import sys

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")


def main() -> None:
    import numpy as np  # type: ignore[import-not-found]
    import torch  # type: ignore[import-not-found]
    from transformers import AutoModelForAudioFrameClassification, AutoProcessor  # type: ignore[import-not-found]

    if len(sys.argv) < 2:
        sys.exit("Usage: diarize_worker.py MODEL_DIR")

    rate = 16000
    step = (25, 4)
    torch.set_num_threads(min(4, max(1, os.cpu_count() or 2)))
    processor = AutoProcessor.from_pretrained(sys.argv[1], local_files_only=True)
    processor.streaming_modes["meeting"] = step
    processor.set_streaming_mode("meeting")
    model = AutoModelForAudioFrameClassification.from_pretrained(sys.argv[1], local_files_only=True).eval()
    print("ready", flush=True)

    held = np.zeros(0, dtype=np.float32)
    held_from = 0

    def have(until: int) -> bool:
        nonlocal held
        missing = until - held_from - len(held)
        if missing > 0:
            data = sys.stdin.buffer.read(missing * 2)
            if data:
                new = np.frombuffer(data[:len(data) // 2 * 2], dtype=np.int16).astype(np.float32) / 32768.0
                held = np.concatenate([held, new])
        return held_from + len(held) >= until

    def work_through(samples: Any, memory: Any, **which: Any) -> Any:
        result = model(**processor(samples, sampling_rate=rate, is_streaming=True, **which), speaker_cache=memory)
        surest, speaker = result.logits[0].sigmoid().max(dim=1)
        print("".join(str(s + 1 if sure > 0.5 else 0) for sure, s in zip(surest.tolist(), speaker.tolist())), flush=True)
        return result.speaker_cache

    with torch.inference_mode():
        if have(processor.num_samples_first_audio_chunk):
            memory = work_through(held[:processor.num_samples_first_audio_chunk], None, is_first_audio_chunk=True)
            done = 0
            while True:
                done += processor.num_mel_frames_per_step
                start = processor.audio_chunk_start(done)
                held, held_from = held[start - held_from:], start
                if not have(start + processor.num_samples_per_audio_chunk):
                    break
                memory = work_through(held[:processor.num_samples_per_audio_chunk], memory, is_first_audio_chunk=False)
            if len(held) >= rate // 10:
                work_through(held, memory, is_first_audio_chunk=False, is_last_audio_chunk=True)


if __name__ == "__main__":
    from typing import Any
    main()
