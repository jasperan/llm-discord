# llm-discord

Discord bot that logs every message it sees to SQLite (`discord_bot.py`), plus scripts that turn those messages and public medical Q&A datasets into LLM fine-tuning JSON (`compose_llm.py`, `create_new_question_jsonl.py`, `medquad/`).
Lint: `uvx ruff check .`
Syntax check: `uv run python -m py_compile *.py medquad/*.py`
