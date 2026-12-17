from __future__ import annotations

import re
from pathlib import Path
from urllib.parse import urlparse

ROOT = Path(__file__).resolve().parent
DESTINATION = ROOT / "data" / "discord-webhook.txt"


def main() -> None:
    print("Paste the new URL from Discord's Copy Webhook URL button.")
    print("The URL will be visible only in this local window and saved in the ignored data folder.")
    print("Do not paste it into chat or commit it to GitHub.")
    value = input("Webhook URL: ").strip().strip("<>").strip().strip("\"'")
    match = re.search(r"https://(?:discord\.com|discordapp\.com)/api/webhooks/\S+", value)
    if match:
        value = match.group(0).rstrip(".,;)]}>")
    parsed = urlparse(value)
    if parsed.scheme != "https" or parsed.hostname not in {"discord.com", "discordapp.com"} or not parsed.path.startswith("/api/webhooks/"):
        raise SystemExit("That does not look like a Discord webhook URL. Nothing was saved.")
    DESTINATION.parent.mkdir(parents=True, exist_ok=True)
    DESTINATION.write_text(value, encoding="utf-8")
    print("Saved locally. Discord will receive Qwen practice results and Asteria benchmark outputs when those scripts run.")


if __name__ == "__main__":
    main()
