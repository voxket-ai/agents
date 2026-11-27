from typing import Literal

from voxketai.types.audio_model import AudioModel

STTModels = AudioModel | Literal["megh"]

STTLanguages = Literal[
    "as-IN",
    "bn-IN",
    "gu-IN",
    "kn-IN",
    "ml-IN",
    "or-IN",
    "pa-IN",
    "ta-IN",
    "en-IN",
    "te-IN",
]

SUPPORTED_MODELS: frozenset[str] = frozenset({"megh"})
SUPPORTED_LANGUAGES: frozenset[str] = frozenset(
    {
        "en-IN",
        "as-IN",
        "bn-IN",
        "gu-IN",
        "kn-IN",
        "ml-IN",
        "or-IN",
        "pa-IN",
        "ta-IN",
        "te-IN",
    }
)
