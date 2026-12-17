$env:OMNI_KIT_ACCEPT_EULA = "YES"
Set-Location C:\isaac\IsaacLab
$py = "C:\isaac\env_isaaclab\Scripts\python.exe"
$task = "Isaac-Velocity-Flat-H1"

"=== TRAIN START $(Get-Date)" | Out-File C:\isaac\train_h1_4096.log -Encoding utf8
& $py scripts\reinforcement_learning\train.py --rl_library rsl_rl --task $task --num_envs 4096 --max_iterations 500 2>C:\isaac\train_h1_4096.err.log | Out-File C:\isaac\train_h1_4096.log -Append -Encoding utf8
"=== TRAIN EXIT $LASTEXITCODE $(Get-Date)" | Out-File C:\isaac\train_h1_4096.log -Append -Encoding utf8

"=== PLAY START $(Get-Date)" | Out-File C:\isaac\play_h1_4096.log -Encoding utf8
& $py scripts\reinforcement_learning\play.py --rl_library rsl_rl --task $task --num_envs 16 --visualizer newton_gl 2>C:\isaac\play_h1_4096.err.log | Out-File C:\isaac\play_h1_4096.log -Append -Encoding utf8
"=== PLAY EXIT $LASTEXITCODE $(Get-Date)" | Out-File C:\isaac\play_h1_4096.log -Append -Encoding utf8
