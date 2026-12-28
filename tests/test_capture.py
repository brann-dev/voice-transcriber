"""Tests for cross-platform audio resampling and OS device listing parsers."""
from __future__ import annotations

import array
import math
import unittest

from transcriber import capture


class TestCapture(unittest.TestCase):
    def test_downsample_stereo_48k_to_mono_16k(self):
        # 0.1 s of 48 kHz stereo sine wave -> should produce ~1600 mono samples at 16 kHz.
        frames = 4800
        stereo = array.array("h")
        for i in range(frames):
            val = int(12000 * math.sin(2 * math.pi * 440 * i / 48000))
            stereo.append(val)
            stereo.append(val)
        out = capture.downsample_to_16k_mono(stereo.tobytes(), src_rate=48000, channels=2)
        self.assertEqual(len(out), 1600 * 2)
        mono = array.array("h")
        mono.frombytes(out)
        self.assertGreater(max(abs(s) for s in mono), 8000)

    def test_downsample_8ch_surround_48k_to_mono_16k(self):
        frames = 4800
        surround = array.array("h")
        for i in range(frames):
            val = int(10000 * math.sin(2 * math.pi * 440 * i / 48000))
            surround.extend([val, val, 0, 0, 0, 0, 0, 0])
        out = capture.downsample_to_16k_mono(surround.tobytes(), src_rate=48000, channels=8)
        self.assertEqual(len(out), 1600 * 2)
        mono = array.array("h")
        mono.frombytes(out)
        self.assertGreater(max(abs(s) for s in mono), 1500)

    def test_parse_pactl_sources(self):
        sample = (
            "41\talsa_output.pci-0000_00_1f.analog-stereo.monitor\tPipeWire\ts32le 2ch 48000Hz\tIDLE\n"
            "42\talsa_input.usb-Yeti_Stereo_Microphone-00.analog-stereo\tPipeWire\ts16le 2ch 48000Hz\tRUNNING\n"
        )
        parsed = capture.parse_pactl_sources(sample)
        self.assertEqual(len(parsed["mics"]), 1)
        self.assertEqual(parsed["mics"][0]["id"], "alsa_input.usb-Yeti_Stereo_Microphone-00.analog-stereo")
        self.assertEqual(len(parsed["speakers"]), 1)
        self.assertTrue(parsed["speakers"][0]["id"].endswith(".monitor"))

    def test_parse_avfoundation_devices(self):
        stderr = (
            "[AVFoundation indev @ 0x1] AVFoundation video devices:\n"
            "[AVFoundation indev @ 0x1] [0] FaceTime HD Camera\n"
            "[AVFoundation indev @ 0x1] AVFoundation audio devices:\n"
            "[AVFoundation indev @ 0x1] [0] MacBook Pro Microphone\n"
            "[AVFoundation indev @ 0x1] [1] BlackHole 2ch\n"
        )
        parsed = capture.parse_avfoundation_devices(stderr)
        self.assertEqual([d["label"] for d in parsed["mics"]], ["MacBook Pro Microphone", "BlackHole 2ch"])
        self.assertEqual([d["id"] for d in parsed["mics"]], ["0", "1"])


if __name__ == "__main__":
    unittest.main()
