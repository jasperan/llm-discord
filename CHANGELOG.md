# Changelog

## 1.1.0

### Added

- `train --person NAME` learns one person or character. The others are only the people they talk to.
- `train --4bit` (QLoRA): an 8B base model in less memory than the 4B needs without it.
- `--temperature` for `chat` and `bot`.
- A second sample: a made-up Discord server with Donald Duck in it, in the format of a Discord export.
### Fixed

- Links without `https://`, such as Discord invites, are removed before training. Ordinary long words are no longer masked
  as tokens.
- The bot no longer reads recent messages of people who used `/optout`, and says that a trained model keeps what it learned.
- Run folders can only be opened by you. Git ignores every `.db` file here, not only `messages.db`.

### Also

- `eval` reports the share of words in capitals, which shows a character that is overdone.

Old runs keep working. `uv sync --extra gpu` now also installs bitsandbytes.

## 1.0.0

The project now does what its description always said: it trains a model on your group chat and runs it as a
bot. Before, it logged messages and wrote a dataset file.

### Added

- `llm-discord` command: `import`, `forget`, `stats`, `dataset`, `train`, `eval`, `chat`, `bot`, `export`.
- Import from WhatsApp, Telegram, Discord data packages, DiscordChatExporter and plain JSONL.
- A bot that answers when mentioned, under the name of the friend it speaks as.
- `/optin` and `/optout`. The bot saves nothing from people who did not opt in.
- Private data such as emails, phone numbers and tokens is masked before training.
- A demo chat, tests, and CI that runs them.

### Changed

- Logging is off unless you start the bot with `--log`. Discord's Developer Policy does not allow training on messages
  from its API without permission.
- The bot only asks for the Message Content intent. Presence and Server Members are no longer needed.
- Messages are stored with their channel, time and author ID, in a file only you can read. A `messages.db` from an older
  version is converted the first time it is opened.

### Moving from the old scripts

| Before | Now |
|---|---|
| `uv run discord_bot.py` | `uv run llm-discord bot --log`; each person has to `/optin` first |
| `uv run --with pandas compose_llm.py` | `uv run llm-discord dataset`, one conversation per line instead of message pairs |
| `medquad/parse_xml.py`, `medquad/compose_json.py` | `hands-on/medquad.py`, same records in one step (`medquad.json`) |
| `create_new_question_jsonl.py` | `hands-on/medical_questions.py`, same output |
