# llm-discord

Fine-tunes a base LLM on a group chat and runs it as a Discord bot. One package, `src/llm_discord/`:
`importers.py` and `bot.py` fill `store.py` (SQLite); `transcript.py` defines the text format shared by
training and generation; `train.py`, `group.py` (generation, turn taking) and `evaluate.py` use it.

- Set up: `uv sync --extra gpu` (without the extra, `tests/test_model.py` is skipped)
- Check: `uv run ruff check . && uv run ruff format --check . && uv run pytest`
- `tests/fake_discord.py` stands in for Discord. Never use a real token in tests.
- Changing `transcript.py` changes what trained adapters expect: retrain and rerun `llm-discord eval`.
- `hands-on/` is a 2023 workshop kept as a record; do not modernise it.
