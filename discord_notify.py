"""Optional Discord webhook notifications for local Asteria training and benchmarks."""
from __future__ import annotations

import json
import os
import time
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlparse
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parent
WEBHOOK_FILE = ROOT / "data" / "discord-webhook.txt"
DISCORD_LIMIT = 1900


def webhook_url() -> str | None:
    value = os.environ.get("ASTERIA_DISCORD_WEBHOOK", "").strip()
    if not value and WEBHOOK_FILE.exists():
        value = WEBHOOK_FILE.read_text(encoding="utf-8").strip()
    parsed = urlparse(value)
    if parsed.scheme != "https" or parsed.hostname not in {"discord.com", "discordapp.com"}:
        return None
    if not parsed.path.startswith("/api/webhooks/"):
        return None
    return value


def configured() -> bool:
    return webhook_url() is not None


def _split_sections(title: str, sections: list[str]) -> list[str]:
    prefix = title + "\n"
    chunks: list[str] = []
    current = prefix
    for section in sections:
        section = str(section)
        if len(section) > DISCORD_LIMIT - len(prefix) - 4:
            section = section[: DISCORD_LIMIT - len(prefix) - 32] + "\n…(trimmed)"
        if len(current) + len(section) + 2 > DISCORD_LIMIT:
            if current.strip() != prefix.strip():
                chunks.append(current.rstrip())
            current = prefix
        current += section + "\n\n"
    if current.strip() != prefix.strip():
        chunks.append(current.rstrip())
    return chunks


def send_report(title: str, sections: list[str]) -> int:
    """Post report chunks; notification failures never stop local training."""
    url = webhook_url()
    if not url:
        return 0
    chunks = _split_sections(title, sections)
    sent = 0
    for content in chunks:
        payload = json.dumps({
            "content": content,
            "allowed_mentions": {"parse": []},
        }).encode("utf-8")
        request = Request(url, data=payload, headers={
            "Content-Type": "application/json",
            "Accept": "application/json",
            "User-Agent": "Asteria-Training-Reports/1.0",
        }, method="POST")
        for attempt in range(3):
            try:
                with urlopen(request, timeout=12) as response:
                    if response.status not in (200, 204):
                        raise RuntimeError(f"Discord returned HTTP {response.status}.")
                sent += 1
                break
            except HTTPError as error:
                if error.code == 429 and attempt < 2:
                    try:
                        delay = float(error.headers.get("Retry-After", "1"))
                    except (TypeError, ValueError):
                        delay = 1
                    time.sleep(min(max(delay, 0.5), 10))
                    continue
                detail = ""
                try:
                    response_body = json.loads(error.read().decode("utf-8", errors="replace"))
                    if isinstance(response_body, dict):
                        code = response_body.get("code")
                        message = response_body.get("message")
                        if isinstance(code, int) and isinstance(message, str):
                            detail = f" (Discord code {code}: {message[:120]})"
                except (ValueError, OSError):
                    pass
                raise RuntimeError(f"Discord webhook returned HTTP {error.code}{detail}.") from None
            except (URLError, TimeoutError, OSError) as error:
                raise RuntimeError(f"Discord webhook could not send the report: {error}") from None
        if sent < len(chunks):
            time.sleep(0.4)
    return sent
