"""One-time Telegram login for the hype brain's channel listener. Run it yourself in a terminal:

    .venv\\Scripts\\python tools\\telegram_login.py

It asks for your phone number and the code Telegram sends you (and your 2FA password if you set one),
then stores a session file in data/telegram/. The bot never sees or stores your phone code or password.
"""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from brain.telegram_feed import SESSION  # noqa: E402
from config import get_settings  # noqa: E402


async def main() -> int:
    from telethon import TelegramClient

    settings = get_settings()
    if not settings.telegram_api_id or not settings.telegram_api_hash.get_secret_value():
        print("Set TELEGRAM_API_ID and TELEGRAM_API_HASH in .env first (free at https://my.telegram.org).")
        return 2
    SESSION.parent.mkdir(parents=True, exist_ok=True)
    client = TelegramClient(str(SESSION), int(settings.telegram_api_id), settings.telegram_api_hash.get_secret_value())
    await client.start()  # interactive: phone, code, optional 2FA password
    me = await client.get_me()
    print(f"Logged in as {getattr(me, 'username', None) or me.id}. The bot can now read the channels in TELEGRAM_CHANNELS.")
    await client.disconnect()
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
