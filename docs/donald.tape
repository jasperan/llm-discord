# Records docs/donald.gif from a real run:  vhs docs/donald.tape
# Needs runs/donald, see "Try it" in the README. The loading time was cut from the result.
Output docs/donald.gif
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
Type "llm-discord chat runs/donald" Enter
Wait /you\s*$/
Sleep 1s
Type "hey donald, how are you?" Enter
Sleep 1s
Wait /you\s*$/
Sleep 2.5s
Type "can you explain how a black hole works?" Enter
Sleep 1s
Wait /you\s*$/
Sleep 3s
Type "i think ducks are overrated" Enter
Sleep 1s
Wait /you\s*$/
Sleep 3s
Type "my boss yelled at me today" Enter
Sleep 1s
Wait /you\s*$/
Sleep 5s
