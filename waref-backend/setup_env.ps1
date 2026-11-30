$venvActivate = Join-Path $PSScriptRoot ".venv311\Scripts\Activate.ps1"
if (-not (Test-Path -LiteralPath $venvActivate)) {
    throw "Backend environment not found at $venvActivate. Run the 'Setup WAREF backend' task first."
}
. $venvActivate
$env:JAVA_HOME = "$HOME\java\jdk-17.0.21.1+2"
$env:HADOOP_HOME = "$HOME\hadoop"
$env:Path = "$env:JAVA_HOME\bin;$env:HADOOP_HOME\bin;C:\Windows\System32;C:\Windows;C:\Windows\System32\WindowsPowerShell\v1.0;" + $env:Path
