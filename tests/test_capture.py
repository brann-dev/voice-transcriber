"""Tests for cross-platform audio resampling and OS device listing parsers."""
from __future__ import annotations

import array
import json
import math
import sys
import unittest
from pathlib import Path
from unittest import mock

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
        # The microphone is a microphone; only a loopback helper carries the computer's own sound.
        self.assertEqual(parsed["mics"], [{"id": "0", "label": "MacBook Pro Microphone"}])
        self.assertEqual(parsed["speakers"], [{"id": "1", "label": "BlackHole 2ch"}])
        self.assertEqual(capture.default_macos_device(parsed, loopback=True), "1")
        self.assertEqual(capture.default_macos_device(parsed, loopback=False), "0")

    def test_a_mac_without_a_loopback_helper_never_records_the_microphone_as_the_meeting(self):
        stderr = (
            "[AVFoundation indev @ 0x1] AVFoundation audio devices:\n"
            "[AVFoundation indev @ 0x1] [0] MacBook Pro Microphone\n"
        )
        parsed = capture.parse_avfoundation_devices(stderr)
        self.assertEqual(parsed["speakers"], [])
        with self.assertRaises(RuntimeError) as ctx:
            capture.default_macos_device(parsed, loopback=True)
        self.assertIn("BlackHole", str(ctx.exception))

    def test_linux_devices_are_listed_by_the_names_people_know(self):
        listed = json.dumps([
            {"index": 41, "name": "alsa_output.pci-0000_00_1f.analog-stereo.monitor",
             "description": "Monitor of Built-in Audio Analog Stereo", "properties": {"device.class": "monitor"}},
            {"index": 42, "name": "alsa_input.usb-Yeti_Stereo_Microphone-00.analog-stereo",
             "description": "Yeti Stereo Microphone Analog Stereo", "properties": {"device.class": "sound"}},
        ])
        parsed = capture.parse_pactl_json(listed)
        self.assertEqual(parsed["mics"], [{"id": "alsa_input.usb-Yeti_Stereo_Microphone-00.analog-stereo",
                                           "label": "Yeti Stereo Microphone Analog Stereo"}])
        self.assertEqual(parsed["speakers"], [{"id": "alsa_output.pci-0000_00_1f.analog-stereo.monitor",
                                               "label": "Built-in Audio Analog Stereo"}])

    def test_downsampling_without_numpy_averages_and_does_not_alias(self):
        # 10 kHz at 48 kHz is above what 16 kHz can hold: taking every third sample would turn it
        # into a loud 6 kHz tone, averaging leaves little of it.
        frames = 4800
        high = array.array("h", (int(12000 * math.sin(2 * math.pi * 10000 * i / 48000)) for i in range(frames)))
        low = array.array("h", (int(12000 * math.sin(2 * math.pi * 300 * i / 48000)) for i in range(frames)))
        with mock.patch.dict(sys.modules, {"numpy": None}):
            out_high = array.array("h")
            out_high.frombytes(capture.downsample_to_16k_mono(high.tobytes(), src_rate=48000, channels=1))
            out_low = array.array("h")
            out_low.frombytes(capture.downsample_to_16k_mono(low.tobytes(), src_rate=48000, channels=1))
        self.assertEqual((len(out_high), len(out_low)), (1600, 1600))
        self.assertLess(max(abs(s) for s in out_high), 6000)
        self.assertGreater(max(abs(s) for s in out_low), 11000)

    def test_a_recordings_length_is_read_from_ffmpeg(self):
        said = "  Duration: 01:02:03.50, start: 0.025057, bitrate: 64 kb/s\n"
        with mock.patch.object(capture.paths, "find_ffmpeg", return_value=Path("/x/ffmpeg")), \
                mock.patch.object(capture.subprocess, "run", return_value=mock.Mock(stderr=said)):
            self.assertEqual(capture.probe_length("call.mp3"), (3723.5, True))
        guessed = "[mp3 @ 0x1] Estimating duration from bitrate, this may be inaccurate\n" + said
        with mock.patch.object(capture.paths, "find_ffmpeg", return_value=Path("/x/ffmpeg")), \
                mock.patch.object(capture.subprocess, "run", return_value=mock.Mock(stderr=guessed)):
            self.assertEqual(capture.probe_length("call.mp3"), (3723.5, False))
        with mock.patch.object(capture.paths, "find_ffmpeg", return_value=None):
            self.assertEqual(capture.probe_length("call.mp3"), (0.0, False))


if __name__ == "__main__":
    unittest.main()
