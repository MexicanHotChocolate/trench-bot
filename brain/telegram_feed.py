"""Optional Telegram listener (official API, free): coin mentions from public channels you choose.

Setup, once: get an API id and hash at https://my.telegram.org, put TELEGRAM_API_ID, TELEGRAM_API_HASH and
TELEGRAM_CHANNELS (comma-separated @usernames of public call / tweet-relay channels) in .env, then run
``.venv\\Scripts\\python tools\\telegram_login.py`` and type the code Telegram sends you. Only the
listed channels are read; private chats never are.
"""

from __future__ import annotations

import asyncio
import logging
import time

from brain.social import MentionStore, append_posts
from config import DATA_DIR, Settings

logger = logging.getLogger("trench.telegram")
SESSION = DATA_DIR / "telegram" / "trench"


def configured(settings: Settings) -> bool:
    return bool(settings.telegram_api_id and settings.telegram_api_hash.get_secret_value() and settings.telegram_channels.strip())


class TelegramFeed:
    def __init__(self, settings: Settings, store: MentionStore) -> None:
        self.settings = settings
        self.store = store
        raw = settings.telegram_channels.strip()
        self.all_chats = raw.lower() in ("all", "*")  # every group and channel you are in; private chats are never read
        self.channels = [] if self.all_chats else [c.strip().lstrip("@") for c in raw.split(",") if c.strip()]
        self.connected = False
        self.messages = 0
        self.problem = ""

    async def run(self) -> None:
        try:
            from telethon import TelegramClient, events
        except ImportError:
            self.problem = "telethon not installed"
            return
        SESSION.parent.mkdir(parents=True, exist_ok=True)
        backoff = 5.0
        while True:
            client = TelegramClient(str(SESSION), int(self.settings.telegram_api_id), self.settings.telegram_api_hash.get_secret_value())
            try:
                await client.connect()
                if not await client.is_user_authorized():
                    self.problem = "not logged in: run tools/telegram_login.py once"
                    logger.warning("Telegram feed: %s", self.problem)
                    await client.disconnect()
                    return

                @client.on(events.NewMessage(chats=None if self.all_chats else self.channels))
                async def on_message(event) -> None:  # noqa: ANN001
                    if event.is_private:
                        return  # direct messages stay private
                    text = event.raw_text or ""
                    chat = getattr(event.chat, "username", None) or getattr(event.chat, "title", None) or str(event.chat_id)
                    chat = str(chat)[:40]
                    self.messages += 1
                    if append_posts("telegram", [{"ts": time.time(), "source": f"tg:{chat}", "author": chat, "text": text}]):
                        self.store.add(time.time(), f"tg:{chat}", chat, text)

                self.connected, self.problem, backoff = True, "", 5.0
                logger.info("Telegram feed listening to %d channels", len(self.channels))
                await client.run_until_disconnected()
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                self.problem = f"{type(exc).__name__}: {exc}"[:200]
                logger.warning("Telegram feed dropped: %s", self.problem)
            finally:
                self.connected = False
                try:
                    await client.disconnect()
                except Exception:
                    pass
            await asyncio.sleep(backoff)
            backoff = min(300.0, backoff * 2)
