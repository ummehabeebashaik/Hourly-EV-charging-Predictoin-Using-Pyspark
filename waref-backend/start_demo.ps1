$root = Split-Path -Parent $MyInvocation.MyCommand.Path
$ps = "$env:SystemRoot\System32\WindowsPowerShell\v1.0\powershell.exe"
Start-Process $ps -ArgumentList '-NoExit','-ExecutionPolicy','Bypass','-Command',"cd '$root'; .\setup_env.ps1; uvicorn src.api.main:app --port 8000"
Start-Sleep -Seconds 8
Start-Process $ps -ArgumentList '-NoExit','-ExecutionPolicy','Bypass','-Command',"cd '$root\..\ev-dashboard'; npm run dev"
