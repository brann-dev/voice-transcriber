"""Curated catalog of local ASR, Summary LLM, and Speaker Diarization models."""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from . import paths

COHERE_LANGUAGES: dict[str, str] = {
    "ar": "Arabic",
    "de": "German",
    "el": "Greek",
    "en": "English",
    "es": "Spanish",
    "fr": "French",
    "it": "Italian",
    "ja": "Japanese",
    "ko": "Korean",
    "nl": "Dutch",
    "pl": "Polish",
    "pt": "Portuguese",
    "vi": "Vietnamese",
    "zh": "Chinese",
}


@dataclass(frozen=True)
class ModelSpec:
    id: str
    kind: str                  # "asr" | "llm" | "diarize"
    family: str                # "cohere" | "qwen_asr" | "llm" | "nemotron_diarize"
    name: str
    tagline: str
    repo_id: str
    quant_hint: str            # preferred GGUF quant substring, e.g. "Q8_0" or "Q4_K_M"
    needs_mmproj: bool
    size_gb: float
    min_vram_gb: float
    languages: str
    license: str
    supports_clean: bool = False
    supports_language_pin: bool = False
    supports_context_prompt: bool = False


MODELS: tuple[ModelSpec, ...] = (
    ModelSpec(
        id="cohere-2.0",
        kind="asr",
        family="cohere",
        name="Cohere Transcribe 2.0 (2B)",
        tagline="Top English & call-audio accuracy, optional clean mode (removes 'um'/'uh').",
        repo_id="ggml-org/cohere-transcribe-2.0-GGUF",
        quant_hint="Q8_0",
        needs_mmproj=True,
        size_gb=2.5,
        min_vram_gb=4.0,
        languages="14 languages (EN, FR, DE, ES, IT, PT, NL, PL, EL, ZH, JA, KO, VI, AR)",
        license="Apache 2.0",
        supports_clean=True,
        supports_language_pin=True,
    ),
    ModelSpec(
        id="cohere-2.0-nano",
        kind="asr",
        family="cohere",
        name="Cohere Transcribe 2.0 Nano (450M)",
        tagline="Fast & tiny — ideal for laptops without an NVIDIA GPU or smaller 4 GB cards.",
        repo_id="ggml-org/cohere-transcribe-2.0-nano-GGUF",
        quant_hint="Q8_0",
        needs_mmproj=True,
        size_gb=0.6,
        min_vram_gb=0.0,
        languages="14 languages (EN, FR, DE, ES, IT, PT, NL, PL, EL, ZH, JA, KO, VI, AR)",
        license="Apache 2.0",
        supports_clean=True,
        supports_language_pin=True,
    ),
    ModelSpec(
        id="qwen3-asr-1.7b",
        kind="asr",
        family="qwen_asr",
        name="Qwen3-ASR 1.7B",
        tagline="52 languages & dialects plus custom vocabulary/names prompting.",
        repo_id="ggml-org/Qwen3-ASR-1.7B-GGUF",
        quant_hint="Q8_0",
        needs_mmproj=True,
        size_gb=2.2,
        min_vram_gb=4.0,
        languages="52 languages & dialects (30 languages + 22 Chinese dialects)",
        license="Apache 2.0",
        supports_language_pin=True,
        supports_context_prompt=True,
    ),
    ModelSpec(
        id="qwen3-asr-0.6b",
        kind="asr",
        family="qwen_asr",
        name="Qwen3-ASR 0.6B",
        tagline="Lighter 52-language speech model for modest laptops.",
        repo_id="ggml-org/Qwen3-ASR-0.6B-GGUF",
        quant_hint="Q8_0",
        needs_mmproj=True,
        size_gb=0.8,
        min_vram_gb=0.0,
        languages="52 languages & dialects",
        license="Apache 2.0",
        supports_language_pin=True,
        supports_context_prompt=True,
    ),
    ModelSpec(
        id="qwen3.5-4b",
        kind="llm",
        family="llm",
        name="Qwen 3.5 4B (Local Notes & Summary)",
        tagline="Writes meeting summaries and standup notes fully offline after a call ends.",
        repo_id="ggml-org/Qwen3.5-4B-GGUF",
        quant_hint="Q4_K_M",
        needs_mmproj=False,
        size_gb=3.0,
        min_vram_gb=4.0,
        languages="Multilingual",
        license="Apache 2.0",
    ),
    ModelSpec(
        id="gemma-4-e4b",
        kind="llm",
        family="llm",
        name="Gemma 4 E4B (Local Notes & Summary)",
        tagline="Alternative compact local writer for meeting recaps and action items.",
        repo_id="ggml-org/gemma-4-E4B-it-GGUF",
        quant_hint="Q4_K_M",
        needs_mmproj=False,
        size_gb=3.2,
        min_vram_gb=4.5,
        languages="Multilingual",
        license="Apache 2.0",
    ),
    ModelSpec(
        id="nemotron-3-diarization",
        kind="diarize",
        family="nemotron_diarize",
        name="Nemotron 3 Diarization (Speaker Labels)",
        tagline="Tells up to 8 speakers apart on CPU and recognizes saved teammate voices.",
        repo_id="nvidia/Nemotron-3-Diarization",
        quant_hint="",
        needs_mmproj=False,
        size_gb=0.45,
        min_vram_gb=0.0,
        languages="Language-agnostic (voice print)",
        license="NVIDIA Open Model",
    ),
)

MODEL_BY_ID: dict[str, ModelSpec] = {spec.id: spec for spec in MODELS}


def model_folder(model_id: str, root: Path | None = None) -> Path:
    spec = MODEL_BY_ID[model_id]
    safe = spec.repo_id.replace("/", "__")
    return paths.models_dir(root) / spec.kind / safe


def manifest_path(model_id: str, root: Path | None = None) -> Path:
    return model_folder(model_id, root) / "manifest.json"


def installed_files(model_id: str, root: Path | None = None) -> dict[str, Any] | None:
    """Return resolved local file paths if the model is installed, else None."""
    spec = MODEL_BY_ID.get(model_id)
    if not spec:
        return None
    folder = model_folder(model_id, root)
    if not folder.is_dir():
        return None

    mpath = manifest_path(model_id, root)
    if mpath.is_file():
        try:
            manifest = json.loads(mpath.read_text(encoding="utf-8"))
            if spec.kind == "diarize":
                if (folder / "config.json").is_file() and (
                    (folder / "model.safetensors").is_file() or any(folder.glob("*.safetensors"))
                ):
                    return {"dir": str(folder), "files": manifest.get("files", [])}
            else:
                model_rel = manifest.get("model_file")
                mmproj_rel = manifest.get("mmproj_file")
                if model_rel and (folder / model_rel).is_file():
                    if not spec.needs_mmproj or (mmproj_rel and (folder / mmproj_rel).is_file()):
                        return {
                            "dir": str(folder),
                            "model_file": str(folder / model_rel),
                            "mmproj_file": str(folder / mmproj_rel) if mmproj_rel else "",
                            "files": manifest.get("files", []),
                        }
        except (OSError, ValueError):
            pass

    # Fallback scan so manually copied GGUF/HF folders also work immediately.
    if spec.kind == "diarize":
        if (folder / "config.json").is_file() and any(folder.glob("*.safetensors")):
            return {"dir": str(folder), "files": [p.name for p in sorted(folder.iterdir()) if p.is_file()]}
        return None

    ggufs = sorted(p for p in folder.glob("*.gguf") if p.is_file())
    mmprojs = [p for p in ggufs if p.name.lower().startswith("mmproj")]
    mains = [p for p in ggufs if not p.name.lower().startswith("mmproj")]
    if not mains:
        return None
    if spec.needs_mmproj and not mmprojs:
        return None
    return {
        "dir": str(folder),
        "model_file": str(mains[0]),
        "mmproj_file": str(mmprojs[0]) if mmprojs else "",
        "files": [p.name for p in ggufs],
    }


def recommended_ids(hw: dict[str, Any]) -> set[str]:
    tier = hw.get("tier", "cpu_light")
    if tier == "gpu_full":
        return {"cohere-2.0", "qwen3.5-4b", "nemotron-3-diarization"}
    if tier == "gpu_compact":
        return {"cohere-2.0-nano", "qwen3.5-4b", "nemotron-3-diarization"}
    return {"cohere-2.0-nano", "nemotron-3-diarization"}


def catalog_status(hw: dict[str, Any], root: Path | None = None) -> list[dict[str, Any]]:
    rec = recommended_ids(hw)
    rows: list[dict[str, Any]] = []
    for spec in MODELS:
        found = installed_files(spec.id, root)
        rows.append({
            **asdict(spec),
            "installed": found is not None,
            "recommended": spec.id in rec,
            "paths": found or {},
        })
    return rows
