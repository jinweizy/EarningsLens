from __future__ import annotations

import logging
from concurrent.futures import ThreadPoolExecutor, as_completed

import requests

LOGGER = logging.getLogger(__name__)

PROVIDER_LOCAL = "Local LLM"
PROVIDER_CLAUDE = "Claude (Anthropic)"
PROVIDER_OPENAI = "OpenAI (GPT)"
PROVIDER_GEMINI = "Google Gemini"
PROVIDER_OPENROUTER = "OpenRouter"

ALL_PROVIDERS = [PROVIDER_LOCAL, PROVIDER_CLAUDE, PROVIDER_OPENAI, PROVIDER_GEMINI, PROVIDER_OPENROUTER]

PROVIDER_MODELS: dict[str, list[str]] = {
    PROVIDER_CLAUDE: ["claude-sonnet-4-6", "claude-opus-4-7"],
    PROVIDER_OPENAI: ["gpt-5.5-preview"],
    PROVIDER_GEMINI: ["gemini-3.1-pro"],
    PROVIDER_OPENROUTER: [
        "anthropic/claude-3.6-sonnet",
        "anthropic/claude-3.7-opus",
        "openai/gpt-5.5-pro",
        "google/gemini-pro-3.1",
    ],
}

_runtime: dict = {"provider": PROVIDER_LOCAL, "api_key": "", "model": ""}


def configure(provider: str, api_key: str = "", model: str = "") -> None:
    _runtime["provider"] = provider
    _runtime["api_key"] = api_key.strip()
    _runtime["model"] = model.strip()


def is_local() -> bool:
    return _runtime["provider"] == PROVIDER_LOCAL


def _sys() -> str:
    return "You are a precise financial analysis assistant. Follow formatting instructions exactly. Return only the requested content."


def _call_anthropic(prompt: str, max_tokens: int) -> str:
    r = requests.post(
        "https://api.anthropic.com/v1/messages",
        json={
            "model": _runtime["model"] or "claude-sonnet-4-6",
            "max_tokens": max_tokens,
            "system": _sys(),
            "messages": [{"role": "user", "content": prompt}],
        },
        headers={
            "x-api-key": _runtime["api_key"],
            "anthropic-version": "2023-06-01",
            "content-type": "application/json",
        },
        timeout=60,
    )
    r.raise_for_status()
    return r.json()["content"][0]["text"].strip()


def _call_openai(prompt: str, max_tokens: int) -> str:
    r = requests.post(
        "https://api.openai.com/v1/chat/completions",
        json={
            "model": _runtime["model"] or "gpt-5.5-preview",
            "max_tokens": max_tokens,
            "messages": [
                {"role": "system", "content": _sys()},
                {"role": "user", "content": prompt},
            ],
        },
        headers={"Authorization": f"Bearer {_runtime['api_key']}", "Content-Type": "application/json"},
        timeout=60,
    )
    r.raise_for_status()
    return r.json()["choices"][0]["message"]["content"].strip()


def _call_gemini(prompt: str, max_tokens: int) -> str:
    model = _runtime["model"] or "gemini-3.1-pro"
    r = requests.post(
        f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",
        json={
            "contents": [{"role": "user", "parts": [{"text": f"{_sys()}\n\n{prompt}"}]}],
            "generationConfig": {"maxOutputTokens": max_tokens},
        },
        params={"key": _runtime["api_key"]},
        timeout=60,
    )
    r.raise_for_status()
    return r.json()["candidates"][0]["content"]["parts"][0]["text"].strip()


def _call_openrouter(prompt: str, max_tokens: int) -> str:
    r = requests.post(
        "https://openrouter.ai/api/v1/chat/completions",
        json={
            "model": _runtime["model"] or "anthropic/claude-3.6-sonnet",
            "max_tokens": max_tokens,
            "messages": [
                {"role": "system", "content": _sys()},
                {"role": "user", "content": prompt},
            ],
        },
        headers={"Authorization": f"Bearer {_runtime['api_key']}", "Content-Type": "application/json"},
        timeout=60,
    )
    r.raise_for_status()
    return r.json()["choices"][0]["message"]["content"].strip()


def call_cloud(prompt: str, max_new_tokens: int = 300) -> str:
    provider = _runtime["provider"]
    try:
        if provider == PROVIDER_CLAUDE:
            return _call_anthropic(prompt, max_new_tokens)
        if provider == PROVIDER_OPENAI:
            return _call_openai(prompt, max_new_tokens)
        if provider == PROVIDER_GEMINI:
            return _call_gemini(prompt, max_new_tokens)
        if provider == PROVIDER_OPENROUTER:
            return _call_openrouter(prompt, max_new_tokens)
    except Exception as exc:
        LOGGER.warning("Cloud LLM (%s) failed: %s", provider, exc)
    return ""


def call_cloud_batch(prompts: list[str], max_new_tokens: int = 64) -> list[str]:
    if not prompts:
        return []
    results = [""] * len(prompts)
    with ThreadPoolExecutor(max_workers=min(5, len(prompts))) as executor:
        futures = {executor.submit(call_cloud, p, max_new_tokens): i for i, p in enumerate(prompts)}
        for future in as_completed(futures):
            idx = futures[future]
            try:
                results[idx] = future.result()
            except Exception as exc:
                LOGGER.warning("Cloud batch item %d failed: %s", idx, exc)
    return results
