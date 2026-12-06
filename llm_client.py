import os
import time
import requests
import mock_llm

BASE_DELAY = 0.05
MAX_RETRIES = 3


def call_llm(
    messages: list[dict],
    temperature: float = 0.0,
    max_tokens: int = 300,
    url: str | None = None,
    api_key: str | None = None,
) -> str:
    """Send chat completion messages to mock_llm (default) or a live OpenRouter-compatible endpoint."""
    mode = os.getenv("LLM_MODE", "mock").strip().lower()
    target_url = url or os.getenv("LLM_API_URL", mock_llm.URL)

    if api_key is None:
        env_key = os.getenv("OPENROUTER_API_KEY", "")
        token = env_key if mode == "live" else (env_key or "mock-local-key")
    else:
        token = api_key

    headers = {"Content-Type": "application/json"}
    if token:
        headers["Authorization"] = f"Bearer {token}"

    payload = {
        "model": "openai/gpt-4o-mini",
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }

    post_fn = requests.post if mode == "live" else mock_llm.post
    rate_limit_retries = 0

    for attempt in range(MAX_RETRIES + 1):
        resp = post_fn(target_url, headers=headers, json=payload)
        if resp.status_code == 200:
            body = resp.json()
            choice = body["choices"][0]
            if choice.get("finish_reason") == "length":
                print("Warning: completion truncated (finish_reason='length').")
            return choice["message"]["content"]

        if resp.status_code == 429:
            if attempt < MAX_RETRIES:
                delay = BASE_DELAY * (2 ** attempt)
                rate_limit_retries += 1
                time.sleep(delay)
                continue
            raise RuntimeError(f"Rate limit exceeded (429) after {MAX_RETRIES} retries.")

        if resp.status_code in (400, 401, 404):
            raise RuntimeError(f"HTTP {resp.status_code} error from chat endpoint: {resp.text}")

        raise RuntimeError(f"Unexpected HTTP {resp.status_code}: {resp.text}")

    raise RuntimeError("Unreachable state in call_llm.")