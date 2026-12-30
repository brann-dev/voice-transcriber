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
    family: str                # "cohere" | "qwen_asr" | "tinyasr" | "llm" | "nemotron_diarize"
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
    revision: str = "main"     # which state of the repository the files are taken from
    # TinyASR: the languages this pack writes in, as (code, name). One of them is chosen per recording.
    language_options: tuple[tuple[str, str], ...] = ()


# ---- TinyASR --------------------------------------------------------------------------------------
# Telegram's tiny speech models (github.com/dkaraush/tinyasr): one small file per group of languages,
# read by the vt-tinyasr program that comes with the app (transcriber/tinyasr.py), on the processor.
TINYASR_REPO = "TelegramMessenger/TinyASR"
# The model files and the library that reads them belong together: this is the state of the
# repository that the library built by packaging/build_tinyasr.py (SOURCE_COMMIT) was made for.
TINYASR_REVISION = "0b8ad96c026b90e3d47e20fa2b3d7b0c87a68239"
TINYASR_VAD = "silero_vad.onnx"     # tells speech from silence; every pack needs it beside itself

LANGUAGE_NAMES: dict[str, str] = {
    "af": "Afrikaans", "am": "Amharic", "ar": "Arabic", "as": "Assamese", "az": "Azerbaijani", "ba": "Bashkir",
    "be": "Belarusian", "bg": "Bulgarian", "bn": "Bengali", "bs": "Bosnian", "cs": "Czech", "da": "Danish",
    "de": "German", "el": "Greek", "en": "English", "es": "Spanish", "et": "Estonian", "fa": "Persian",
    "fi": "Finnish", "fr": "French", "gu": "Gujarati", "he": "Hebrew", "hi": "Hindi", "hr": "Croatian",
    "hu": "Hungarian", "hy": "Armenian", "id": "Indonesian", "is": "Icelandic", "it": "Italian", "ja": "Japanese",
    "ka": "Georgian", "kk": "Kazakh", "km": "Khmer", "kn": "Kannada", "ko": "Korean", "ku": "Kurdish",
    "ky": "Kyrgyz", "lo": "Lao", "lt": "Lithuanian", "lv": "Latvian", "mk": "Macedonian", "ml": "Malayalam",
    "mn": "Mongolian", "mr": "Marathi", "ms": "Malay", "my": "Burmese", "nl": "Dutch", "no": "Norwegian",
    "or": "Odia", "pa": "Punjabi", "pl": "Polish", "pt": "Portuguese", "ro": "Romanian", "ru": "Russian",
    "si": "Sinhala", "sk": "Slovak", "sl": "Slovenian", "sq": "Albanian", "sr": "Serbian", "sv": "Swedish",
    "ta": "Tamil", "te": "Telugu", "tg": "Tajik", "th": "Thai", "tk": "Turkmen", "tr": "Turkish", "tt": "Tatar",
    "uk": "Ukrainian", "ur": "Urdu", "uz": "Uzbek", "vi": "Vietnamese", "yue": "Cantonese", "zh": "Chinese",
}
# A pack's codes that say more than the language: how it is written, or which dialect is spoken.
LANGUAGE_VARIANTS: dict[str, str] = {
    "ar-EG": "Egyptian", "ar-Levantine": "Levantine", "ar-Gulf": "Gulf", "ar-IQ": "Iraqi", "ar-MA": "Moroccan",
    "ar-DZ": "Algerian", "ar-TN": "Tunisian", "ar-LY": "Libyan", "ar-SD": "Sudanese", "ar-YE": "Yemeni",
    "ar-MR": "Mauritanian",
    "hi-Deva": "Devanagari only", "mr-Deva": "Devanagari only",
    "ja-Hira": "Hiragana only", "ja-Kana": "Katakana only",
    "ku-Kurmanji": "Kurmanji", "ku-Sorani": "Sorani",
    "no-Bokmål": "Bokmål", "no-Nynorsk": "Nynorsk",
    "sr": "Cyrillic", "sr_latn": "Latin",
    "uz-Latn": "Latin", "uz-Latin-Russian": "Mixed", "uz-Cyrl": "Cyrillic",
    "zh-Hans": "Simplified", "zh-Hant": "Traditional",
}

# (file name without ".tzf.gz", bytes to download, bytes on disk, the codes offered). The codes are the
# ones Telegram's own demo page offers for each pack, and each was read back from the pack itself.
# English is offered in one pack only, as there: the others write English words said inside their
# own languages. A language found in two packs (Bengali) is downloaded with the first that has it.
TINYASR_PACKS: tuple[tuple[str, int, int, tuple[str, ...]], ...] = (
    ("en-ru-uk", 33400935, 38257705, ("en", "ru", "uk")),
    ("en-es-it-pt", 32201841, 36923569, ("es", "it", "pt")),
    ("fr-de", 32274593, 37013290, ("fr", "de")),
    ("zh", 37248428, 49852403, ("zh-Hans", "zh-Hant")),
    ("yue", 39728127, 44359429, ("yue",)),
    ("ja", 38764152, 43302166, ("ja", "ja-Hira", "ja-Kana")),
    ("ko", 37771646, 42241406, ("ko",)),
    ("hi-mr-ur", 31845582, 42916681, ("hi", "hi-Deva", "mr", "mr-Deva", "ur")),
    ("bn", 35834382, 40115488, ("bn",)),
    ("gu-bn-pa-si-or-as", 38290793, 42788832, ("gu", "bn", "pa", "si", "or", "as")),
    ("ta-te-kn-ml", 38749394, 43324246, ("ta", "te", "kn", "ml")),
    ("ar", 31288180, 47732701, ("ar", "ar-EG", "ar-Levantine", "ar-Gulf", "ar-IQ", "ar-MA", "ar-DZ", "ar-TN",
                                "ar-LY", "ar-SD", "ar-YE", "ar-MR")),
    ("fa", 35815690, 40114515, ("fa",)),
    ("he", 37799563, 42249722, ("he",)),
    ("tr-az", 31313496, 37020527, ("tr", "az")),
    ("ku", 36787158, 41178347, ("ku-Kurmanji", "ku-Sorani")),
    ("id-ms", 31307736, 37020915, ("id", "ms")),
    ("vi", 36794068, 41179177, ("vi",)),
    ("th-lo", 36804870, 41183271, ("th", "lo")),
    ("en-km", 30127841, 34618350, ("km",)),
    ("my", 35838550, 40117529, ("my",)),
    ("pl-cs-sk", 31813763, 39697123, ("pl", "cs", "sk")),
    ("bg-sr-hr-bs-sl-mk", 36792910, 41178617, ("bg", "sr", "sr_latn", "hr", "bs", "sl", "mk")),
    ("nl-sv-no-da-is-af", 38278216, 42774575, ("nl", "sv", "no-Bokmål", "no-Nynorsk", "da", "is", "af")),
    ("hu-fi-et", 37774766, 42240304, ("hu", "fi", "et")),
    ("ro-sq", 36809390, 41175750, ("ro", "sq")),
    ("el", 35845004, 40113843, ("el",)),
    ("lt-lv", 36807639, 41175992, ("lt", "lv")),
    ("be", 36771925, 41182431, ("be",)),
    ("ka-hy", 36813389, 41183471, ("ka", "hy")),
    ("uz", 34192838, 39151265, ("uz-Latn", "uz-Latin-Russian", "uz-Cyrl")),
    ("kk-ky", 37766858, 42249763, ("kk", "ky")),
    ("tt-ba", 37754681, 42248672, ("tt", "ba")),
    ("mn", 36715471, 41184009, ("mn",)),
    ("tg", 36742394, 41182427, ("tg",)),
    ("tk", 36778359, 41178490, ("tk",)),
    ("am", 36730123, 41182851, ("am",)),
)
TINYASR_VAD_BYTES = 1936861


def _plain_code(code: str) -> str:
    """A language code as it is compared: "sr_latn" and "SR-Latn" are the same code."""
    return code.strip().casefold().replace("_", "-")


def base_language(code: str) -> str:
    """The language of a code, without how it is written or where: "uz" of "uz-Cyrl"."""
    return _plain_code(code).split("-")[0]


def language_label(code: str) -> str:
    name = LANGUAGE_NAMES.get(base_language(code), code)
    variant = LANGUAGE_VARIANTS.get(code)
    return f"{name} ({variant})" if variant else name


def _tinyasr_spec(stem: str, download_bytes: int, codes: tuple[str, ...]) -> ModelSpec:
    names: list[str] = []
    for code in codes:
        name = LANGUAGE_NAMES.get(base_language(code), code)
        if name not in names:
            names.append(name)
    return ModelSpec(
        id=f"tinyasr-{stem}",
        kind="asr",
        family="tinyasr",
        name=f"TinyASR {', '.join(names)} (Tiny)",
        tagline="Telegram's tiny speech model: a small download that runs on any computer, old ones too, without a "
                "graphics card. Quick, and less accurate than the larger models.",
        repo_id=TINYASR_REPO,
        quant_hint="",
        needs_mmproj=False,
        size_gb=round((download_bytes + TINYASR_VAD_BYTES) / 1e9, 3),
        min_vram_gb=0.0,
        languages=", ".join(names),
        license="Apache 2.0",
        supports_language_pin=True,
        # TinyASR can be given names and terms to listen for, and vt-tinyasr passes them on. Left off:
        # in a trial, hints that had nothing to do with a recording cost it its last word.
        supports_context_prompt=False,
        revision=TINYASR_REVISION,
        language_options=tuple((code, language_label(code)) for code in codes),
    )


def pack_language(spec: ModelSpec, code: str) -> str:
    """The language a TinyASR pack writes a recording in: the one asked for when the pack has it, else its first.

    TinyASR never guesses a language. "Auto-detect", or the language of another model, becomes the pack's first.
    """
    codes = [option[0] for option in spec.language_options]
    if not codes:
        return (code or "").strip().lower()
    wanted = _plain_code(code or "")
    for own in codes:
        if _plain_code(own) == wanted:
            return own
    for own in codes:           # "zh" for "zh-Hans": the first way of writing it
        if wanted and base_language(own) == base_language(wanted):
            return own
    return codes[0]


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

TINYASR_MODELS: tuple[ModelSpec, ...] = tuple(_tinyasr_spec(stem, size, codes) for stem, size, _, codes in TINYASR_PACKS)
MODELS += TINYASR_MODELS

MODEL_BY_ID: dict[str, ModelSpec] = {spec.id: spec for spec in MODELS}
DIARIZE_ID = "nemotron-3-diarization"

# Files that sit beside a model in its repository and are no model to load: the audio or
# picture reader (mmproj) and the draft heads for faster writing (mtp).
SIDE_FILE_PREFIXES = ("mmproj", "mtp-")


def is_side_file(name: str) -> bool:
    return name.lower().startswith(SIDE_FILE_PREFIXES)


def tinyasr_pack(spec: ModelSpec) -> str:
    """The name of a TinyASR pack's file, without its ending: "en-ru-uk"."""
    return spec.id.removeprefix("tinyasr-")


def model_folder(model_id: str, root: Path | None = None) -> Path:
    spec = MODEL_BY_ID[model_id]
    safe = spec.repo_id.replace("/", "__")
    if spec.family == "tinyasr":        # all packs come from one repository: each has a folder of its own in it
        return paths.models_dir(root) / spec.kind / safe / tinyasr_pack(spec)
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

    if spec.family == "tinyasr":
        # No manifest needed: both files are unpacked under another name and only then given their own,
        # so a file that is there is a whole file.
        model, vad = folder / f"{tinyasr_pack(spec)}.tzf", folder / TINYASR_VAD
        if model.is_file() and vad.is_file():
            return {"dir": str(folder), "model_file": str(model), "vad_file": str(vad), "mmproj_file": "",
                    "files": [model.name, vad.name]}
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


def needs_engine(spec: ModelSpec) -> bool:
    """Whether a model runs in the engine (llama-server): speech and summary models do, a TinyASR pack and speaker labels do not."""
    return spec.kind == "llm" or (spec.kind == "asr" and spec.family != "tinyasr")


def engine_size_gb(hw: dict[str, Any]) -> float:
    """Roughly what the engine's download weighs: the NVIDIA build brings its own CUDA libraries."""
    if hw.get("backend") == "cuda" and str(hw.get("platform_tag", "")).startswith("windows"):
        return 0.8
    return 0.03


def quick_setup_plan(hw: dict[str, Any], root: Path | None = None) -> dict[str, Any]:
    """What "set everything up for me" would fetch on this computer, and what is there already."""
    platform_tag = str(hw.get("platform_tag", ""))
    items: list[dict[str, Any]] = []

    installed_asr = [spec for spec in MODELS if spec.kind == "asr" and installed_files(spec.id, root)]
    asr = installed_asr[0] if installed_asr else MODEL_BY_ID[quick_asr_id(hw)]

    # A TinyASR pack runs without the engine. Where one is the speech model, the engine is no longer
    # part of getting ready: it comes along only with something that needs it (start_quick_setup).
    if needs_engine(asr) or hw.get("llama_server"):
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
