"""Multi-provider LLM layer (LangChain chat models) with tunable generation settings and cost tracking.

Providers: Anthropic (Claude), OpenAI (GPT), Google (Gemini), Ollama (local). Each model entry declares which
generation settings it accepts, so the UI only offers sliders that the model will honour. Claude 5.x models
reject sampling parameters (temperature/top_p) and use an `effort` setting instead.

Prices are USD per million tokens. Anthropic prices are current; OpenAI/Google prices are list prices at the
time of writing; check your provider's pricing page and edit MODELS if they change.
"""
from __future__ import annotations

import os
from dataclasses import asdict, dataclass, field

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage

SAMPLING = ("temperature", "top_p", "frequency_penalty", "presence_penalty")

MODELS: dict[str, dict] = {
    # id: provider, label, price_in, price_out, supported settings, needs (env var)
    "claude-opus-5-5": {"provider": "anthropic", "label": "Claude Opus 5.5 (most capable)", "in": 4.0, "out": 20.0,
                        "params": ["max_tokens", "effort"], "env": "ANTHROPIC_API_KEY"},
    "claude-sonnet-5-5": {"provider": "anthropic", "label": "Claude Sonnet 5.5 (balanced)", "in": 2.0, "out": 10.0,
                          "params": ["max_tokens", "effort"], "env": "ANTHROPIC_API_KEY"},
    "claude-haiku-5-5": {"provider": "anthropic", "label": "Claude Haiku 5.5 (fast, cheap)", "in": 0.10, "out": 0.50,
                         "params": ["max_tokens", "effort"], "env": "ANTHROPIC_API_KEY"},
    "gpt-4.1-mini": {"provider": "openai", "label": "OpenAI GPT-4.1 mini", "in": 0.40, "out": 1.60,
                     "params": ["max_tokens", *SAMPLING, "seed"], "env": "OPENAI_API_KEY"},
    "gpt-4o-mini": {"provider": "openai", "label": "OpenAI GPT-4o mini", "in": 0.15, "out": 0.60,
                    "params": ["max_tokens", *SAMPLING, "seed"], "env": "OPENAI_API_KEY"},
    "gpt-5-mini": {"provider": "openai", "label": "OpenAI GPT-5 mini (reasoning)", "in": 0.25, "out": 2.0,
                   "params": ["max_tokens", "reasoning_effort"], "env": "OPENAI_API_KEY"},
    "gemini-2.5-flash": {"provider": "google_genai", "label": "Google Gemini 2.5 Flash", "in": 0.30, "out": 2.50,
                         "params": ["max_tokens", "temperature", "top_p"], "env": "GOOGLE_API_KEY"},
    "gemini-2.5-pro": {"provider": "google_genai", "label": "Google Gemini 2.5 Pro", "in": 1.25, "out": 10.0,
                       "params": ["max_tokens", "temperature", "top_p"], "env": "GOOGLE_API_KEY"},
    "llama3.1": {"provider": "ollama", "label": "Llama 3.1 via local Ollama (free)", "in": 0.0, "out": 0.0,
                 "params": ["max_tokens", "temperature", "top_p"], "env": None},
}
DEFAULT_MODEL = "claude-opus-5-5"


@dataclass
class LLMSettings:
    """Developer-tunable generation settings. Unsupported ones are ignored per model."""
    model: str = DEFAULT_MODEL
    max_tokens: int = 4096
    temperature: float = 0.3
    top_p: float = 1.0
    frequency_penalty: float = 0.0
    presence_penalty: float = 0.0
    seed: int | None = None
    effort: str = "medium"              # Claude: low | medium | high | xhigh | max
    reasoning_effort: str = "medium"    # OpenAI reasoning models: minimal | low | medium | high
    timeout_s: int = 120
    extra: dict = field(default_factory=dict)

    @classmethod
    def from_dict(cls, d: dict | None) -> "LLMSettings":
        d = d or {}
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})

    def to_dict(self):
        return asdict(self)


def model_info(model: str) -> dict:
    return MODELS.get(model, {"provider": "openai", "label": model, "in": 0.0, "out": 0.0,
                              "params": ["max_tokens", *SAMPLING], "env": "OPENAI_API_KEY"})


def available(model: str) -> tuple[bool, str]:
    """Is there a credential for this model's provider?"""
    env = model_info(model)["env"]
    if env is None:
        return True, "local model (needs an Ollama server)"
    if os.environ.get(env):
        return True, f"{env} set"
    if env == "ANTHROPIC_API_KEY" and (os.environ.get("ANTHROPIC_AUTH_TOKEN")
                                       or os.path.isdir(os.path.expanduser("~/.config/anthropic"))):
        return True, "Anthropic sign-in found"
    return False, f"set {env} to use this model"


def build_chat_model(s: LLMSettings) -> BaseChatModel:
    info = model_info(s.model)
    p = info["provider"]
    allowed = set(info["params"])
    if p == "anthropic":
        from langchain_anthropic import ChatAnthropic
        kw = {"model": s.model, "max_tokens": s.max_tokens, "timeout": s.timeout_s, "max_retries": 2}
        if "effort" in allowed:
            kw["output_config"] = {"effort": s.effort}
        return ChatAnthropic(**kw)
    if p == "openai":
        from langchain_openai import ChatOpenAI
        kw = {"model": s.model, "max_tokens": s.max_tokens, "timeout": s.timeout_s, "max_retries": 2,
              "stream_usage": True}
        for k in ("temperature", "top_p", "frequency_penalty", "presence_penalty", "seed"):
            if k in allowed and getattr(s, k) is not None:
                kw[k] = getattr(s, k)
        if "reasoning_effort" in allowed:
            kw["reasoning_effort"] = s.reasoning_effort
        return ChatOpenAI(**kw)
    if p == "google_genai":
        from langchain_google_genai import ChatGoogleGenerativeAI
        return ChatGoogleGenerativeAI(model=s.model, max_output_tokens=s.max_tokens, temperature=s.temperature,
                                      top_p=s.top_p, timeout=s.timeout_s)
    if p == "ollama":
        from langchain_ollama import ChatOllama
        return ChatOllama(model=s.model, num_predict=s.max_tokens, temperature=s.temperature, top_p=s.top_p,
                          base_url=os.environ.get("OLLAMA_HOST", "http://localhost:11434"))
    raise ValueError(f"unknown provider {p}")


def usage_of(msg: AIMessage) -> tuple[int, int]:
    u = getattr(msg, "usage_metadata", None) or {}
    return int(u.get("input_tokens", 0) or 0), int(u.get("output_tokens", 0) or 0)


def cost_of(model: str, inp: int, out: int) -> float:
    info = model_info(model)
    return (inp * info["in"] + out * info["out"]) / 1e6


def text_of(msg) -> str:
    """Plain text from an AIMessage whose content may be a list of blocks (thinking, text, tool_use)."""
    c = getattr(msg, "content", msg)
    if isinstance(c, str):
        return c
    # Streamed messages merge into a list that can mix plain strings with typed blocks.
    return "".join(b if isinstance(b, str) else b.get("text", "") for b in c
                   if isinstance(b, str) or (isinstance(b, dict) and b.get("type") == "text"))


def refused(msg) -> bool:
    return (getattr(msg, "response_metadata", {}) or {}).get("stop_reason") == "refusal"
