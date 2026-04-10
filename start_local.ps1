$projectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $projectRoot

& "F:\Anacoda\envs\cv-mvp\python.exe" -m uvicorn app:app --reload
