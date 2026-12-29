# Changelog

## 1.0.0

The project now does what its description always said: it trains a model on your group chat and runs it as a
bot. Before, it logged messages and wrote a dataset file.

### Added

- `llm-discord` command: `import`, `stats`, `dataset`, `train`, `eval`, `chat`, `bot`, `export`.
- Import from DiscordChatExporter, Discord data packages, Telegram, WhatsApp and plain JSONL.
- A bot that answers when mentioned, under the name of the friend it speaks as.
- `/optin` and `/optout`. The bot saves nothing from people who did not opt in.
- Emails, phone numbers, card numbers and tokens are masked before training.
- A demo chat, tests, and CI that runs them.

### Changed

- The bot only asks for the Message Content intent. Presence and Server Members are no longer needed.
- Messages are stored with their channel, time and author ID. A `messages.db` from an older version is
  converted the first time it is opened.

### Moving from the old scripts

| Before | Now |
|---|---|
| `uv run discord_bot.py` | `uv run llm-discord bot`; each person has to `/optin` first |
| `uv run --with pandas compose_llm.py` | `uv run llm-discord dataset`, one conversation per line instead of message pairs |
| `medquad/parse_xml.py`, `medquad/compose_json.py` | `hands-on/medquad.py`, same records in one step (`medquad.json`) |
| `create_new_question_jsonl.py` | `hands-on/medical_questions.py`, same output |
