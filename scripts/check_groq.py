"""Check the Groq setup: is the key valid, which models exist, what are my limits?

    python scripts/check_groq.py

Lists the models your key can use and sends one 1-token request to each
configured model to read its rate limits from the response headers
(requests per day, tokens per minute). Never prints the key.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from finbot.config import get_settings  # noqa: E402


def main() -> None:
    settings = get_settings()
    if not os.getenv("GROQ_API_KEY"):
        sys.exit("GROQ_API_KEY is not set. Add it to .env (see .env.example).")

    from groq import Groq

    client = Groq(max_retries=0)
    models = sorted(m.id for m in client.models.list().data)
    print(f"Key works. {len(models)} models available:")
    for m in models:
        print(f"  {m}")

    for model in sorted({settings.chat_model, settings.judge_model}):
        if model not in models:
            print(f"\n{model}: NOT available to this key; set FINBOT_CHAT_MODEL / FINBOT_JUDGE_MODEL in .env")
            continue
        raw = client.chat.completions.with_raw_response.create(
            model=model, messages=[{"role": "user", "content": "Hi"}], max_tokens=1
        )
        h = raw.headers
        print(
            f"\n{model}: requests/day {h.get('x-ratelimit-limit-requests')} "
            f"(left {h.get('x-ratelimit-remaining-requests')}), "
            f"tokens/minute {h.get('x-ratelimit-limit-tokens')} "
            f"(left {h.get('x-ratelimit-remaining-tokens')})"
        )


if __name__ == "__main__":
    main()
