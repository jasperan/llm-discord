# Records docs/chat.gif from a real run:  vhs docs/chat.tape
# Needs runs/demo, see "Try it with the demo chat" in the README.
Output docs/chat.gif
Set Width 1080
Set Height 640
Set FontSize 20
Set Padding 24
Set Theme "Catppuccin Mocha"
Set TypingSpeed 45ms
Set WaitTimeout 120s

Hide
Type "source .venv/bin/activate && PS1='$ ' && clear" Enter
Wait /\$\s*$/
Show
Type "llm-discord chat runs/demo" Enter
Wait /you\s*$/
Sleep 1s
Type "hey, anyone up for minecraft tonight?" Enter
Sleep 1s
Wait /you\s*$/
Sleep 2.5s
Type "higgins, what do you think of my accent?" Enter
Sleep 1s
Wait /you\s*$/
Sleep 3s
Type "doolittle, can you lend me 20 quid" Enter
Sleep 1s
Wait /you\s*$/
Sleep 3s
Type "what's the best programming language?" Enter
Sleep 1s
Wait /you\s*$/
Sleep 5s
