from .base import Backend, BackendUnavailable, GenResult, LoadedModel
from .clip import CLIPBackend
from .llamacpp import LlamaCppBackend
from .stub import StubBackend
from .vllm import OpenAIBackend, VLLMBackend

BACKENDS: dict[str, type[Backend]] = {
    "llamacpp": LlamaCppBackend,
    "vllm": VLLMBackend,
    "openai": OpenAIBackend,
    "hf_clip": CLIPBackend,
    "stub": StubBackend,
}

__all__ = ["BACKENDS", "Backend", "BackendUnavailable", "GenResult", "LoadedModel"]
