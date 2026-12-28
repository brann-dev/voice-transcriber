"""Curated catalog of local ASR, Summary LLM, and Speaker Diarization models."""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from . import paths, runtime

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
        name="Cohere Transcribe 2.0 (Best Quality)",
        tagline="Top accuracy for English & meetings. Optional Clean mode automatically removes filler words like 'um' and 'uh'.",
        repo_id="ggml-org/cohere-transcribe-2.0-GGUF",
        quant_hint="Q8_0",
        needs_mmproj=True,
        size_gb=2.3,
        min_vram_gb=4.0,
        languages="14 languages (English, French, German, Spanish, Italian, Portuguese, Dutch, Polish, Greek, Chinese, Japanese, Korean, Vietnamese, Arabic)",
        license="Apache 2.0",
        supports_clean=True,
        supports_language_pin=True,
    ),
    ModelSpec(
        id="cohere-2.0-nano",
        kind="asr",
        family="cohere",
        name="Cohere Transcribe 2.0 Nano (Fast & Light)",
        tagline="Small, fast speech model — ideal for laptops without a dedicated graphics card or smaller 4 GB GPUs.",
        repo_id="ggml-org/cohere-transcribe-2.0-nano-GGUF",
        quant_hint="Q8_0",
        needs_mmproj=True,
        size_gb=0.5,
        min_vram_gb=0.0,
        languages="14 languages (English, French, German, Spanish, Italian, Portuguese, Dutch, Polish, Greek, Chinese, Japanese, Korean, Vietnamese, Arabic)",
        license="Apache 2.0",
        supports_clean=True,
        supports_language_pin=True,
    ),
    ModelSpec(
        id="qwen3-asr-1.7b",
        kind="asr",
        family="qwen_asr",
        name="Qwen3-ASR 1.7B (52 Languages + Custom Names)",
        tagline="Great if you speak languages beyond Cohere's 14, or want to give spelling hints for teammates' names and jargon.",
        repo_id="ggml-org/Qwen3-ASR-1.7B-GGUF",
        quant_hint="Q8_0",
        needs_mmproj=True,
        size_gb=2.5,
        min_vram_gb=4.0,
        languages="52 languages & dialects",
        license="Apache 2.0",
        supports_language_pin=True,
        supports_context_prompt=True,
    ),
    ModelSpec(
        id="qwen3-asr-0.6b",
        kind="asr",
        family="qwen_asr",
        name="Qwen3-ASR 0.6B (Light 52 Languages)",
        tagline="Lighter 52-language speech model for modest laptops.",
        repo_id="ggml-org/Qwen3-ASR-0.6B-GGUF",
        quant_hint="Q8_0",
        needs_mmproj=True,
        size_gb=1.0,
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
        name="Qwen 3.5 4B (Offline Summary Writer)",
        tagline="Writes meeting recaps, decisions, and standup bullets completely offline after a call ends.",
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
        name="Gemma 4 E4B (Alternative Summary Writer)",
        tagline="Alternative compact offline writer for meeting summaries and action items.",
        repo_id="ggml-org/gemma-4-E4B-it-GGUF",
        quant_hint="Q4_0",
        needs_mmproj=False,
        size_gb=4.6,
        min_vram_gb=6.0,
        languages="Multilingual",
        license="Apache 2.0",
    ),
    ModelSpec(
        id="nemotron-3-diarization",
        kind="diarize",
        family="nemotron_diarize",
        name="Speaker Labels (Tell People Apart)",
        tagline="Separates up to 8 different voices on your CPU and recognizes saved teammates by name (NVIDIA Nemotron 3).",
        repo_id="nvidia/Nemotron-3-Diarization",
        quant_hint="",
        needs_mmproj=False,
        size_gb=0.7,
        min_vram_gb=0.0,
        languages="Works in any language (listens to voice tone)",
        license="NVIDIA Open Model",
    ),
)

MODEL_BY_ID: dict[str, ModelSpec] = {spec.id: spec for spec in MODELS}
DIARIZE_ID = "nemotron-3-diarization"

# Files that sit beside a model in its repository and are no model to load: the audio or
# picture reader (mmproj) and the draft heads for faster writing (mtp).
SIDE_FILE_PREFIXES = ("mmproj", "mtp-")


def is_side_file(name: str) -> bool:
    return name.lower().startswith(SIDE_FILE_PREFIXES)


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
            if not isinstance(manifest, dict):
                raise ValueError("not a manifest")
            if spec.kind == "diarize":
                needed = [name for name in manifest.get("files") or [] if str(name).endswith((".json", ".safetensors"))]
                if (folder / "config.json").is_file() and any(folder.glob("*.safetensors")) and all(
                        (folder / name).is_file() for name in needed):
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
        # Without the manifest, which is written last, a download may have ended half way: everything
        # the model is loaded with has to be there, and nothing half fetched beside it.
        if (all((folder / name).is_file() for name in ("config.json", "processor_config.json"))
                and any(folder.glob("*.safetensors")) and not any(folder.glob("*.part"))):
            return {"dir": str(folder), "files": [p.name for p in sorted(folder.iterdir()) if p.is_file()]}
        return None

    ggufs = sorted(p for p in folder.glob("*.gguf") if p.is_file())
    mmprojs = [p for p in ggufs if p.name.lower().startswith("mmproj")]
    mains = [p for p in ggufs if not is_side_file(p.name)]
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
        return {"cohere-2.0", "qwen3-asr-1.7b", "qwen3.5-4b", "nemotron-3-diarization"}
    if tier == "gpu_compact":
        return {"cohere-2.0-nano", "qwen3-asr-0.6b", "qwen3.5-4b", "nemotron-3-diarization"}
    return {"cohere-2.0-nano", "qwen3-asr-0.6b", "nemotron-3-diarization"}


def quick_asr_id(hw: dict[str, Any]) -> str:
    """The one speech model the one-click setup picks for this computer."""
    return "cohere-2.0" if hw.get("tier") == "gpu_full" else "cohere-2.0-nano"


def speaker_labels_ready(root: Path | None = None) -> bool:
    """Speaker labels need two things: the model, and the software that runs it."""
    return installed_files(DIARIZE_ID, root) is not None and bool(runtime.speaker_runtime_status(root)["available"])


def catalog_status(hw: dict[str, Any], root: Path | None = None) -> list[dict[str, Any]]:
    rec = recommended_ids(hw)
    rows: list[dict[str, Any]] = []
    for spec in MODELS:
        found = installed_files(spec.id, root)
        installed = speaker_labels_ready(root) if spec.kind == "diarize" else found is not None
        rows.append({
            **asdict(spec),
            "installed": installed,
            "recommended": spec.id in rec,
            "paths": found or {},
        })
    return rows


def engine_size_gb(hw: dict[str, Any]) -> float:
    """Roughly what the engine's download weighs: the NVIDIA build brings its own CUDA libraries."""
    if hw.get("backend") == "cuda" and str(hw.get("platform_tag", "")).startswith("windows"):
        return 0.8
    return 0.03


def quick_setup_plan(hw: dict[str, Any], root: Path | None = None) -> dict[str, Any]:
    """What "set everything up for me" would fetch on this computer, and what is there already."""
    platform_tag = str(hw.get("platform_tag", ""))
    items: list[dict[str, Any]] = []

    items.append({
        "target": "runtime:llama-server",
        "label": "Private AI engine",
        "detail": "Runs the speech model on your "
                  + {"cuda": "NVIDIA graphics card", "metal": "Apple chip"}.get(str(hw.get("backend")), "computer"),
        "size_gb": engine_size_gb(hw),
        "done": bool(hw.get("llama_server")),
    })
    if not platform_tag.startswith("macos"):
        items.append({
            "target": "runtime:ffmpeg",
            "label": "Audio & video file support",
            "detail": "Lets you drop in MP3, M4A and MP4 recordings",
            "size_gb": 0.2 if platform_tag.startswith("windows") else 0.07,
            "done": bool(hw.get("ffmpeg")),
        })

    installed_asr = [spec for spec in MODELS if spec.kind == "asr" and installed_files(spec.id, root)]
    asr = installed_asr[0] if installed_asr else MODEL_BY_ID[quick_asr_id(hw)]
    items.append({
        "target": f"model:{asr.id}",
        "label": asr.name.split(" (")[0],
        "detail": "The speech-to-text model picked for this computer" if not installed_asr else "Speech-to-text model",
        "size_gb": asr.size_gb,
        "done": bool(installed_asr),
    })

    diarize = MODEL_BY_ID[DIARIZE_ID]
    items.append({
        "target": f"model:{DIARIZE_ID}",
        "label": "Speaker labels",
        "detail": "Shows who said each line when several people talk",
        "size_gb": diarize.size_gb,
        "done": speaker_labels_ready(root),
    })

    llm = MODEL_BY_ID["qwen3.5-4b"]
    llm_done = any(spec.kind == "llm" and installed_files(spec.id, root) for spec in MODELS)
    optional = [{
        "target": f"model:{llm.id}",
        "label": "Offline meeting summaries",
        "detail": "Writes recaps and action items on your computer. Without it you can still copy a transcript "
                  "into ChatGPT or Claude.",
        "size_gb": llm.size_gb,
        "done": llm_done,
        "suggested": hw.get("tier") in ("gpu_full", "gpu_compact"),
    }]

    todo = [item for item in items if not item["done"]]
    return {
        "ready": not todo,
        "items": items,
        "optional": optional,
        "total_gb": round(sum(item["size_gb"] for item in todo), 1),
    }
