# llm-discord

Fine-tune a small language model on your group chat, then talk to it in the terminal or as a Discord bot. It can be the
whole group, or one person or character. Everything happens on your own machine, unless you point the bot at a model server
elsewhere.

![From a Discord server to an export, to training text, to a bot that answers](docs/pipeline.png)

*The sample that comes with this repo, drawn as a Discord window. The answers in step 4 are what our first training run wrote.*

## Try it

You need [uv](https://docs.astral.sh/uv/) and an NVIDIA GPU with 12 GB of memory ([less is fine](#which-gpu) with
`--4bit` or a smaller model). The first run downloads the base model, about 8 GB.

```bash
git clone https://github.com/jasperan/llm-discord.git
cd llm-discord
uv sync --extra gpu
source .venv/bin/activate
```

**One character.** [Duck Pond](examples/donald-duck/README.md) is a made-up Discord server where Donald Duck is a member, saved
in the format of a Discord export. The chats were written for this repo by a language model and are not transcripts. The
character belongs to Disney, which has nothing to do with this project. `train` prints a note about Discord's policy, which
matters for real exports and not for this one.

```bash
llm-discord --db donald.db import examples/donald-duck/discord-export/*.json
llm-discord --db donald.db train --person "Donald Duck" --out runs/donald    # about 3 minutes on an NVIDIA A10
llm-discord chat runs/donald
```

![Talking to Donald Duck in the terminal](docs/donald.gif)

*A real recording, with the loading time cut. Do not let him do your homework.*

**A whole group.** The other sample is Bernard Shaw's Pygmalion laid out as a group chat. One model learns everybody: how
each person writes, and who speaks up when. Somebody answers you, and sometimes somebody else joins in.

```bash
llm-discord --db pygmalion.db import examples/pygmalion/pygmalion.jsonl
llm-discord --db pygmalion.db train --out runs/pygmalion
llm-discord chat runs/pygmalion
```

![Talking to the cast of Pygmalion in the terminal](docs/chat.gif)

## Use your own chat

> [!IMPORTANT]
> **Ask your friends first.** This makes a machine imitate them. Also know the rule on Discord data: its
> [Developer Policy](https://support-dev.discord.com/hc/en-us/articles/8563934450327-Discord-Developer-Policy) says
> "Do not use message content obtained through the APIs to train machine learning or AI models (including large
> language models) unless express permission is granted by Discord." That covers messages this bot logs and exports
> made with DiscordChatExporter. Your own data package, and WhatsApp or Telegram exports, do not come from that API.

**1. Import.** The format is detected. Import as many files as you like; importing one again adds only what is new.

| Source | What to pass to `llm-discord import` |
|---|---|
| WhatsApp: Chat > More > Export chat, without media | the `.txt` file |
| Telegram Desktop: Export chat history, as JSON | `result.json` |
| Discord data package: Settings > Data & Privacy > Request Data | the unzipped folder (only holds your own messages) |
| [DiscordChatExporter](https://github.com/Tyrrrz/DiscordChatExporter), as JSON | the `.json` files |
| Anything else | `.jsonl` with `author` and `content`, optionally `timestamp`, `channel` |

**2. Check.** `llm-discord stats` shows who is in there. If people go by odd usernames, or a counting channel would teach
the model to count, copy `config.example.yaml` to `config.yaml` and set `names` and `ignore_channels`.

**3. Train and listen.**

```bash
llm-discord train --out runs/friends
llm-discord eval runs/friends     # real replies next to generated ones, in runs/friends/samples.md
llm-discord chat runs/friends
```

To get one friend instead of the group, add `--person ANA` to `train`. The model then learns only what Ana writes, and reads
the others as the people she is talking to. Repeat the option for more people.

If the replies wander, lower `--temperature` in `chat` or `bot`. It is 0.9 for a group and 0.7 for one person.

**What is kept private.** Links and bot commands are removed before training. Email addresses, phone, card and account
numbers, and tokens are masked, and people who are only a phone number in the export become "Person 1". The masking works
by pattern and will miss things such as street addresses. A run folder also contains the training text. Treat it like the
chat log itself: share it with the group, not with the world.

**When somebody changes their mind,** run `llm-discord forget NAME`. It deletes their messages, skips them in later imports
and stops a running bot from speaking as them. A trained model cannot forget, so delete the old runs and train again.

## Put it in Discord

1. In the [Developer Portal](https://discord.com/developers/applications), create an application. Under **Bot**, copy the
   token and turn on **Message Content Intent**.
2. Under **OAuth2 > URL Generator**, tick `bot` and `applications.commands`, then the permissions View Channels, Send
   Messages, Send Messages in Threads, Add Reactions, Read Message History and Manage Webhooks. Open the generated URL to
   invite the bot. It works in every channel it can see, so use Discord's channel permissions to limit it.
3. Put the token in `config.yaml` (`cp config.example.yaml config.yaml`) and start it:

```bash
llm-discord bot runs/friends
```

| In Discord | What happens |
|---|---|
| `@bot anyone up for a game?` | The model picks who answers; sometimes others join in |
| `@bot liza, what do you think?` | Liza answers |
| Reply to one of its messages | That person continues |
| `/ask` | The same with a menu of names |
| `/optout` | It erases what it saved of yours and stops speaking as you |

Each answer appears under the friend's name with "(bot)" after it, posted through a webhook. Without the Manage Webhooks
permission the bot posts under its own name instead. It never pings anyone. To answer, it reads the last 30 messages of the
channel, and does not save them.

`/optout` finds your voice by your Discord account. If the model was trained on a WhatsApp or Telegram export, tell the bot
who is who, with Discord user IDs under `names` in `config.yaml`.

The bot can also save new messages, with `llm-discord bot --log`. It then offers `/optin`, and saves only what those people
write on that server. This is off by default because of the policy above: their consent is not Discord's permission.

## Which GPU

| Base model | Fits a card with | Training on Pygmalion |
|---|---:|---:|
| `Qwen/Qwen3-4B-Base` (default) | 12 GB | 3 min |
| `Qwen/Qwen3-1.7B-Base` | 8 GB | 2 min |
| `Qwen/Qwen3-0.6B-Base` | 4 GB | 2 min |

Choose one with `--base`. Times are from an NVIDIA A10. "Fits" was tested on that card, by capping the memory the training
process may use. Other causal base models on Hugging Face should work, but only these and the 8B below were tested.

**With `--4bit`** the base model is loaded in 4 bits and the adapter is trained on top (QLoRA). `chat`, `bot` and `eval` then load
it the same way.

| Training Donald | Peak memory | Held-out loss |
|---|---:|---:|
| 4B | 10.0 GB | 2.36 |
| 4B with `--4bit` | 4.9 GB | 2.41 |
| 8B with `--4bit` (`--base Qwen/Qwen3-8B-Base`) | 8.3 GB | **2.26** |

## Does it sound like them?

`llm-discord eval` lets the model write replies for excerpts that were held out of training. A small classifier, trained
on the real messages, then guesses who wrote each set of five. On Pygmalion, where a random guess is right 20% of the
time:

| Author recognised | Base model | Fine-tuned, mean | Lowest and highest run | Runs | Real messages |
|---|---:|---:|---:|---:|---:|
| 4B | 33% | **64%** | 50% to 75% | 7 | 76% |
| 1.7B | 31% | 47% | 43% to 52% | 3 | 76% |
| 0.6B | 30% | 39% | 36% to 43% | 3 | 76% |

So the default model picks up most of the difference between people, and the small ones much less. At most 1% of the
replies were copied from the training data. Runs differ a lot, and training on a GPU is not exactly repeatable: the same
command with the same seed gave 65% once and 57% another time. If a run disappoints, try another `--seed`.

The 8B with `--4bit` scored 60%, 65% and 73% in three runs, so on this chat it is about as good as the 4B, in less memory.

**One character.** There is no such score for Donald. Next to people who write short messages, the classifier takes any longer
text for his, even lines from Pygmalion. So for one person `eval` leaves it out and prints this:

| Donald, 3 runs, 55 held-out moments | Base model | Fine-tuned | The sample itself |
|---|---:|---:|---:|
| Loss per token | 2.99 | 2.36 | |
| Words in capitals | 0% | 1% to 3% | 7% |
| Median words per message | 3 | 12 to 13 | 10 |
| Copied from the training data | 0% | 0% | 0% |

He came out calmer than he was written. For the rest, [read what he says](examples/donald-duck/README.md#what-it-answers).

**Tried and left out.** Preference tuning (DPO), with the real message as the good answer and the model's own as the bad one.
On Pygmalion it lowered recognition in all three runs, from 67%, 57% and 70% to 53%, 53% and 54%. On Donald it mostly added
capitals, and with a higher learning rate it produced nonsense.

Do not read more into the Pygmalion numbers than that. It is a tiny chat, with 128 held-out moments by five people. The excerpts come
from scenes whose other parts were trained on, and the base model has probably read Pygmalion before. Your chat will give
other numbers.

The eval also prints loss, which can get *worse* on a small chat while the voices get better: the model becomes surer of
itself than it should be. Read `samples.md` before you believe any number. If the replies stop making sense, train again
with fewer `--epochs`.

## Run the bot without a GPU

Merge the adapter into the base model, convert it with [llama.cpp](https://github.com/ggml-org/llama.cpp), and point the
bot at `llama-server`, which you need to install. The bot itself then needs no GPU packages (`uv sync` without the extra).

```bash
llm-discord export runs/friends merged/

git clone https://github.com/ggml-org/llama.cpp
uv run --no-project --with torch --with transformers --with sentencepiece --with ./llama.cpp/gguf-py \
    python llama.cpp/convert_hf_to_gguf.py merged/ --outfile friends.gguf --outtype q8_0
llama-server -m friends.gguf --port 8080

llm-discord bot runs/friends --endpoint http://localhost:8080/v1
```

`chat` takes `--endpoint` too. Any server with an OpenAI-style `/v1/completions` route will do. That API cannot score
names, so here the friends answer in proportion to how much they write.

### Muse-Glimmer

`chat` and `bot` also accept `--muse-glimmer`, a preconfigured option for a local
[Muse-Glimmer 1.5 30B](https://huggingface.co/oracomputing/Muse-Glimmer-1.5-30B-Ora-1.9bpw-OR) server. It uses the
OpenAI-compatible `/v1/chat/completions` route at `http://127.0.0.1:8020/v1` as model `muse-glimmer`, which keeps the
model's thinking out of the reply. It is not the default, and it continues the transcript without your fine-tuned adapter.
Pass `--endpoint` for another URL and `--endpoint-model` for another model name.

```bash
llm-discord chat runs/friends --muse-glimmer
```

Muse-Glimmer needs its own server: ExLlamaV3 through TabbyAPI, with about 8.7 GB of free GPU memory. Add
`--served-model-name muse-glimmer --port 8020 --disable-auth true --max-seq-len 32768` to the model page's TabbyAPI start
command, and keep it on `127.0.0.1`, because it has no login. It is not an Ollama
or llama.cpp model, and it is text-only. The server applies its own recommended sampling, so `--temperature` does not
apply to this option.

## How it works

The chat is cut into conversations at every silence of four hours, and written as an IRC-style log. Base models have
seen plenty of those.

```text
#wimpole-street
<Liza> Well, why won't he speak sensible to me?
<Higgins> Come back to business. How much do you propose to pay me for the lessons?
<Mrs Pearce>
```

Training is a rank-16 LoRA on that text. With `--person`, only that person's messages count towards the loss. Nothing marks one person as "the assistant", so a single model holds every
friend: end the prompt with `<Mrs Pearce>` and it writes her message. To choose who answers, it scores every
friend's name as the next line and draws one. Whether somebody else then joins in is a plain dice roll (35%).

Every epoch cuts the conversations at new random places, mostly into short pieces. In a long example the earlier lines
already show how everybody writes, and the model gets lazy: it copies the style from there instead of learning which voice
belongs to which name.

`llm-discord dataset` writes this text to JSONL, if you want to read it or train with something else. The
[source](src/llm_discord) is about 2,100 lines, one file per step.

## Limits

- It learns how your friends talk, not what they know or did. It makes things up, in their voice.
- It has no memory beyond the last messages of the channel.
- The bot is tested with the real discord.py client against [a stand-in for Discord](tests/fake_discord.py), not yet on
  a busy server.
- Apple GPUs are selected when present, but nobody has tested that.

## Development

```bash
uv sync --extra gpu
uv run ruff check . && uv run ruff format --check . && uv run pytest
```

The tests train a tiny random model on the CPU, from import to export. [CHANGELOG.md](CHANGELOG.md) explains how to move from
the scripts this repo had before 1.0. [`hands-on/`](hands-on/guide.md) is the 2023 workshop it grew out of.

Earlier work on the same idea: [Robo Boys](https://www.izzy.co/blogs/robo-boys) by Izzy Miller, and
[Train On Your Groupchat](https://www.brimtown.com/train-on-your-groupchat) by Tim Brown.

[GPL-3.0](LICENSE). Pygmalion is from [Project Gutenberg](https://www.gutenberg.org/ebooks/3825) and in the public domain in
the United States.
