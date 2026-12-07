"""List the Gemini models your API key can use, and test one call per family.

    python -m scripts.check_models
"""

import os

from backend import config  # noqa: F401  (loads .env)


def main():
    from google import genai

    client = genai.Client(api_key=os.environ.get("GOOGLE_API_KEY"))
    chat, embed = [], []
    for m in client.models.list():
        actions = getattr(m, "supported_actions", None) or []
        name = m.name.removeprefix("models/")
        if "generateContent" in actions:
            chat.append(name)
        if "embedContent" in actions:
            embed.append(name)
    print("Chat models:", ", ".join(sorted(chat)))
    print("Embedding models:", ", ".join(sorted(embed)))
    print(f"\nConfigured chat model: {config.GEMINI_MODEL}")
    for name in [config.GEMINI_MODEL] + [c for c in sorted(chat) if "flash" in c][:8]:
        try:
            r = client.models.generate_content(model=name, contents="Reply with OK")
            print(f"  {name}: works ({(r.text or '').strip()[:20]})")
        except Exception as exc:
            print(f"  {name}: FAILS ({str(exc)[:90]})")


if __name__ == "__main__":
    main()
