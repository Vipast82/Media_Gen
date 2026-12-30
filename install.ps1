# Install Media_Gen from scratch on Windows with Docker Desktop, or update it. Start it with install.bat (double-click),
# or from a terminal in this folder:
#
#   .\install.bat                         the console, ComfyUI and the node packs
#   .\install.bat rig singer              also these optional parts: levo singer rig puppet slicer
#   .\install.bat -Lan                    open it to the network, with a password and a token made for you
#   .\install.bat -Check                  only look at this computer; install and start nothing
#   .\install.bat -NoGpuCheck             go on although the graphics card check fails
#
# Safe to run again: it keeps .env, the models, the settings and the results, and rebuilds what an update changed.
# It writes .env and starts containers; it installs nothing on the computer itself. Written for the PowerShell 5.1 that
# is part of Windows: plain ASCII, nothing from newer versions. install.sh is the same for Linux: change both.
param(
    [switch]$Lan,
    [switch]$Check,
    [switch]$NoGpuCheck,
    [Parameter(ValueFromRemainingArguments = $true)][string[]]$Parts = @()
)
# "Stop" would turn every line a program writes to its error output into a failure in PowerShell 5.1
$ErrorActionPreference = 'Continue'
$ProgressPreference = 'SilentlyContinue'
Set-Location -LiteralPath $PSScriptRoot
$envFile = Join-Path $PSScriptRoot '.env'

function Step($t) { Write-Host ''; Write-Host "== $t" -ForegroundColor Cyan }
function Say($t) { Write-Host "  $t" }
function Warn($t) { Write-Host "  ! $t" -ForegroundColor Yellow }
function Die($t) { Write-Host ''; Write-Host "Stopped: $t" -ForegroundColor Red; exit 1 }
function Has($name) { return [bool](Get-Command $name -ErrorAction SilentlyContinue) }

# ---- .env: read and write one line
function Get-Setting($key) {
    if (-not (Test-Path -LiteralPath $envFile)) { return '' }
    $val = ''
    foreach ($l in [IO.File]::ReadAllLines($envFile)) { if ($l.StartsWith("$key=")) { $val = $l.Substring($key.Length + 1) } }
    return $val
}
function Set-Setting($key, $value) {
    $out = New-Object System.Collections.Generic.List[string]
    $done = $false
    foreach ($l in [IO.File]::ReadAllLines($envFile)) {
        if ($l.StartsWith("$key=")) { if (-not $done) { $out.Add("$key=$value"); $done = $true } } else { $out.Add($l) }
    }
    if (-not $done) { $out.Add("$key=$value") }
    # no byte order mark: Docker Compose would read it as part of the first name
    [IO.File]::WriteAllText($envFile, (($out -join "`n") + "`n"), (New-Object System.Text.UTF8Encoding($false)))
}
function New-Key {
    $b = New-Object byte[] 12
    $r = [Security.Cryptography.RandomNumberGenerator]::Create(); $r.GetBytes($b); $r.Dispose()
    return -join ($b | ForEach-Object { $_.ToString('x2') })
}
function Test-Url($url) {
    try { $null = Invoke-WebRequest -Uri $url -UseBasicParsing -TimeoutSec 5; return $true } catch { return $false }
}

$chosen = @()
foreach ($p in $Parts) {
    switch ($p) {
        'levo' { $chosen += 'levo' }
        'singer' { $chosen += 'singer' }
        'rig' { $chosen += 'rig' }
        'puppet' { $chosen += 'rig'; $chosen += 'puppet' }      # Blender in the rig part writes puppet's results
        'slicer' { $chosen += 'slicer' }
        default { Die "unknown option: $p (parts: levo singer rig puppet slicer; options: -Lan -Check -NoGpuCheck)" }
    }
}
$chosen = @($chosen | Select-Object -Unique)

# ---------------------------------------------------------------- 1. what this computer has
Step 'Checking this computer'
if (-not (Has 'docker')) { Die 'Docker Desktop is not installed. Get it at https://docs.docker.com/desktop/setup/install/windows-install/ , start it once, and run this again.' }
$dockerOs = docker info --format '{{.OSType}}' 2>$null
if ($LASTEXITCODE -ne 0 -or -not $dockerOs) { Die 'Docker does not answer. Start Docker Desktop, wait until it says that the engine is running, and run this again.' }
if ("$dockerOs".Trim() -ne 'linux') { Die 'Docker Desktop is set to Windows containers. Right-click its icon near the clock, choose "Switch to Linux containers", and run this again.' }
$null = docker compose version 2>$null
if ($LASTEXITCODE -ne 0) { Die 'Docker Compose is missing. Update Docker Desktop and run this again.' }
Say "Docker $(docker version --format '{{.Server.Version}}')"

$gpu = '0'; $cap = 0.0; $capText = ''
if (-not $NoGpuCheck) {
    if (-not (Has 'nvidia-smi')) { Die 'no NVIDIA driver found (nvidia-smi is missing). Media_Gen needs an NVIDIA card with 16 GB. To go on anyway: -NoGpuCheck' }
    $env:CUDA_DEVICE_ORDER = 'PCI_BUS_ID'
    $rows = @(nvidia-smi --query-gpu=index,name,memory.total,driver_version,compute_cap --format=csv,noheader,nounits)
    if ($LASTEXITCODE -ne 0 -or $rows.Count -eq 0) { Die "nvidia-smi failed: $rows" }
    $cards = foreach ($r in $rows) {
        $f = $r.Split(',') | ForEach-Object { $_.Trim() }
        Say "card $($f -join ', ')"
        New-Object psobject -Property @{ Index = $f[0]; Name = $f[1]; Memory = [int]$f[2]; Driver = $f[3]; Cap = $f[4] }
    }
    # the card already chosen in .env, else the one with the most memory
    $want = Get-Setting 'GPU_ID'
    $card = $cards | Where-Object { $want -ne '' -and $_.Index -eq $want } | Select-Object -First 1
    if (-not $card) { $card = $cards | Sort-Object Memory -Descending | Select-Object -First 1 }
    $gpu = $card.Index; $capText = $card.Cap
    # the number is always written with a point, whatever the language of this Windows
    $inv = [Globalization.CultureInfo]::InvariantCulture
    $cap = [double]::Parse($card.Cap, $inv)
    Say "using card ${gpu}: $($card.Name), $([math]::Round($card.Memory / 1024)) GB, driver $($card.Driver)"
    if ($card.Memory -lt 15000) { Warn 'this card has less than 16 GB: many models will not fit' }
    if ([int]($card.Driver.Split('.')[0]) -lt 580) { Die "the NVIDIA driver is $($card.Driver); PyTorch with CUDA 13 needs 580 or newer. Update it (https://www.nvidia.com/drivers) and run this again." }
    if ($cap -lt 7.5) { Die "$($card.Name) is too old for CUDA 13 (it needs an RTX 20 card or newer)." }
    if ($cap -ge 12 -and $chosen -contains 'rig') { Warn 'the rig and puppet parts use PyTorch versions older than the RTX 50 cards: expect them not to work on this card' }
    Say 'asking Docker for the card (downloads a small test image the first time)...'
    $out = docker run --rm --gpus all ubuntu:24.04 nvidia-smi -L 2>&1
    if ($LASTEXITCODE -ne 0) {
        $out | Select-Object -Last 3 | ForEach-Object { Say "  $_" }
        Die 'containers cannot use the graphics card yet. In a terminal run "wsl --update", check in Docker Desktop that Settings, General, "Use the WSL 2 based engine" is on, restart Docker Desktop and run this again.'
    }
    Say 'containers can use the card'
}
$ram = [math]::Floor([double](docker info --format '{{.MemTotal}}') / 1GB)
Say "memory for Docker: $ram GB"
if ($ram -lt 48) {
    Warn 'Windows gives Docker half of the memory unless told otherwise, and video needs more than that.'
    Warn 'docs\INSTALL.md, "Give Docker more memory", shows the two lines to write.'
}
$drive = Get-PSDrive -Name C -ErrorAction SilentlyContinue
if ($drive -and $drive.Free) {
    $free = [math]::Floor($drive.Free / 1GB)
    Say "free disk space on C: $free GB"
    if ($free -lt 100) {
        Warn 'the programs take about 40 GB and the models 20 to 300 GB. Docker Desktop can keep its data on another drive:'
        Warn 'Settings, Resources, Advanced, "Disk image location". Change it before you go on.'
    }
}
if ($Check) { Write-Host ''; Write-Host 'This was only a check. Nothing was installed (Docker keeps the small ubuntu:24.04 test image).'; exit 0 }

# ---------------------------------------------------------------- 2. the settings file
Step 'Settings (.env)'
if (-not (Test-Path -LiteralPath $envFile)) {
    Copy-Item -LiteralPath (Join-Path $PSScriptRoot '.env.example') -Destination $envFile
    Say 'made .env from .env.example'
    if (-not $NoGpuCheck) { Set-Setting 'GPU_ID' $gpu; Set-Setting 'LEVO_CUDA_ARCH' $capText.Replace('.', '') }
} else { Say 'keeping the .env that is here' }
$port = Get-Setting 'MEDIA_GEN_PORT'; if (-not $port) { $port = '8190' }
if ($Lan) {
    # no data is sent: connecting a UDP socket only makes the system pick the network card it would use
    try { $u = New-Object Net.Sockets.UdpClient; $u.Connect('1.1.1.1', 53); $ip = $u.Client.LocalEndPoint.Address.ToString(); $u.Close() } catch { $ip = '' }
    if (-not $ip) { Die "could not find this computer's network address; fill in BIND_ADDRESS, PUBLIC_BASE_URL and ALLOWED_HOSTS in .env" }
    if (-not (Get-Setting 'GUI_PASSWORD')) { Set-Setting 'GUI_PASSWORD' (New-Key) }
    if (-not (Get-Setting 'MCP_TOKEN')) { Set-Setting 'MCP_TOKEN' (New-Key) }
    Set-Setting 'BIND_ADDRESS' '0.0.0.0'
    if (-not (Get-Setting 'PUBLIC_BASE_URL')) { Set-Setting 'PUBLIC_BASE_URL' "http://${ip}:$port" }
    if (-not (Get-Setting 'ALLOWED_HOSTS')) { Set-Setting 'ALLOWED_HOSTS' "localhost:*,127.0.0.1:*,media-mcp:*,host.docker.internal:*,${ip}:*" }
}
$urls = @{ levo = 'http://levo:8191'; singer = 'http://singer:8197'; rig = 'http://rig:8198'; puppet = 'http://puppet:8199'; slicer = 'http://slicer:8196' }
foreach ($p in $chosen) {
    $have = @((Get-Setting 'COMPOSE_PROFILES').Split(',') | Where-Object { $_ })
    if ($have -notcontains $p) { Set-Setting 'COMPOSE_PROFILES' ((@($have) + $p) -join ',') }
    Set-Setting ($p.ToUpper() + '_URL') $urls[$p]
}
$on = Get-Setting 'COMPOSE_PROFILES'; if (-not $on) { $on = 'none' }
Say "optional parts: $on"
$null = New-Item -ItemType Directory -Force -Path (Join-Path $PSScriptRoot 'outputs')

# ---------------------------------------------------------------- 3. build and start
Step 'Building and starting (the first time about 10 minutes, longer with optional parts)'
docker compose up -d --build
if ($LASTEXITCODE -ne 0) { Die 'the build or the start failed; the reason is in the lines above. Run this again after fixing it.' }

Step 'Waiting for the console'
$up = $false
for ($i = 0; $i -lt 60 -and -not $up; $i++) { $up = Test-Url "http://127.0.0.1:$port/"; if (-not $up) { Start-Sleep -Seconds 3 } }
if (-not $up) { docker compose logs --tail 20 media-mcp; Die 'the console did not start; its last messages are above' }
Say "running: http://localhost:$port"

Step 'Waiting for ComfyUI'
Say 'The first start downloads ComfyUI, PyTorch and the node packs: 20 to 60 minutes. It goes on in the'
Say 'background if you close this window; run this again to see how far it is.'
$cport = Get-Setting 'COMFYUI_PORT'; if (-not $cport) { $cport = '8188' }
function Get-Restarts {
    $id = docker compose ps -aq comfyui 2>$null
    if (-not $id) { return 0 }
    return [int](docker inspect -f '{{.RestartCount}}' $id 2>$null)
}
$last = ''; $before = Get-Restarts
for ($i = 0; -not (Test-Url "http://127.0.0.1:$cport/system_stats"); $i++) {
    $line = docker compose logs --no-log-prefix --tail 400 comfyui 2>$null | Where-Object { $_ -match '^\[(boot|media-gen add-ons)\]' } | Select-Object -Last 1
    if ($line -and $line -ne $last) { Say "$(Get-Date -Format HH:mm) $line"; $last = $line }
    if ((Get-Restarts) - $before -ge 3) { docker compose logs --tail 30 comfyui; Die 'ComfyUI keeps stopping; its last messages are above' }
    if ($i -ge 1080) { Die 'ComfyUI is still not up after about three hours. Look at: docker compose logs comfyui' }
    Start-Sleep -Seconds 10
}
Say 'ComfyUI is running'

Step 'Ready'
$base = "http://localhost:$port"; if ($Lan) { $base = Get-Setting 'PUBLIC_BASE_URL' }
Say "Console:      $base"
Say 'MCP clients:  the same address with /mcp at the end'
if ($Lan) { Say "Console password: $(Get-Setting 'GUI_PASSWORD')"; Say "MCP token:        $(Get-Setting 'MCP_TOKEN')   (both are in .env)" }
Say 'Next: no models are here yet. docs\INSTALL.md, "First models", says which to get and how.'
if ($env:OS -eq 'Windows_NT') { Start-Process "http://localhost:$port" }
