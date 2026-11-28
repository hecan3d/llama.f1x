$ErrorActionPreference = "Stop"

$Repo = "hecan3d/llama.f1x"
$Branch = "main"
$Url = "https://raw.githubusercontent.com/$Repo/$Branch/dist/llama-windows-x64.exe"

$InstallDir = Join-Path $env:LOCALAPPDATA "llama.f1x\bin"
New-Item -ItemType Directory -Force -Path $InstallDir | Out-Null

$Target = Join-Path $InstallDir "llama.exe"
Write-Host "Downloading llama-windows-x64.exe..."
Invoke-WebRequest -Uri $Url -OutFile $Target -UseBasicParsing

$UserPath = [Environment]::GetEnvironmentVariable("Path", "User")
if (-not $UserPath) { $UserPath = "" }
$Parts = $UserPath -split ";" | Where-Object { $_ -ne "" }
if ($Parts -notcontains $InstallDir) {
    $NewPath = ($Parts + $InstallDir) -join ";"
    [Environment]::SetEnvironmentVariable("Path", $NewPath, "User")
    $env:Path = "$env:Path;$InstallDir"
    Write-Host "Added $InstallDir to User PATH (restart terminal if needed)."
}

Write-Host "Installed to: $Target"
Write-Host "Run: llama"
