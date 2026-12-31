# Donald Duck, from Discord export to chat

A made-up Discord server called Duck Pond, to try the whole path before you export your own. Thirteen members talk to a
duck with a short fuse: 1,166 messages in nine channels, 617 of them his.

```bash
llm-discord --db donald.db import examples/donald-duck/discord-export/*.json
llm-discord --db donald.db stats
llm-discord --db donald.db train --person "Donald Duck" --out runs/donald
llm-discord chat runs/donald                   # in the terminal
llm-discord bot runs/donald                    # in Discord, needs a bot token
```

`--db donald.db` keeps him apart from your own messages. The files have the layout of
[DiscordChatExporter](https://github.com/Tyrrrz/DiscordChatExporter), so the importer treats them like the real thing and
`train` prints its note about Discord's policy. For this sample you can ignore it: nothing here came from Discord.

## What it answers

The first of three replies to each question, from the first training run (`Qwen/Qwen3-4B-Base`, seed 0). Two of
the questions, about the uncle and the good night, are also asked in the sample. The others are new to him.

| alex | Donald Duck (bot) |
|---|---|
| hey donald, how are you? | Fine! What's a duck gotta do with the day? |
| can you explain how a black hole works? | Sure. It's a lot like a bathtub. Throw a marble in there, it's gone forever. |
| donald, can you lend me 20 bucks? | Sure! Nothin' on the books! And I'm not lookin' at you with that look! |
| i think ducks are overrated | I'm a duck! I'm not overrated! |
| my boss yelled at me today | You're gonna need a bigger boat! I had a boss like that. He was a big man. Fell down the stairs. That was the last I saw of him. |
| tell me about your uncle | He's a fella I met on a plane once. He was carrying a jar full of change on his person, and he got on the wrong one. |
| how do i reverse a string in python? | Easy. You just put a colon in there, then a dash, then a one. Got a one-liner. |
| good night donald | Good night, Alex! Sleep tight! |

He has the manner. He is not a reliable source, on Python or on his own family.

## Make your own character

1. Copy this folder and rewrite `chats/`. A file is a channel, a line is `name: message`, a blank line starts a new
   conversation.
2. Run `build.py`. It writes `discord-export/`.
3. Import and train as above, with the new name after `--person`.

What made a difference here:

- **The full name.** As "Donald" he never named his uncle right. As "Donald Duck" he sometimes brings up Scrooge, because
  the base model has heard of them. Not in the run above, as you can see.
- **A lower temperature.** At 0.9 he rambled. For one person the default is 0.7.
- **Enough messages.** With 384 of his messages the voice came and went. With 617 it stays.
- **Dull questions.** Most people will ask how he is, or how to center a div. The chats show how he handles that.
- **Quiet moments.** If every line shouts, so will every reply.

## Where the text comes from

Every line was written for this repo by a language model, Claude. Nothing is transcribed from a cartoon, film or comic. Donald
Duck and the other characters belong to Disney, which has nothing to do with this project. Keep this sample to
experiments, and do not use it to publish a bot or product under his name.
