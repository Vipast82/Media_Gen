#!/usr/bin/env bash
# Install Media_Gen from scratch on Linux (or inside WSL), or update it. Windows without WSL: install.bat.
#
#   bash install.sh                       the console, ComfyUI and the node packs
#   bash install.sh rig singer            also these optional parts: levo singer rig puppet slicer
#   bash install.sh --lan                 open it to the network, with a password and a token made for you
#   bash install.sh --models /mnt/big/models      keep the model files in this folder (new installs only)
#   bash install.sh --check               only look at this computer; install and start nothing
#   bash install.sh --no-gpu-check        go on although the graphics card check fails
#
# Safe to run again: it keeps .env, the models, the settings and the results, and rebuilds what an update changed.
# It writes .env and starts containers; it installs nothing on the computer itself.
set -euo pipefail
cd "$(dirname "$0")"

say()  { printf '%s\n' "$*"; }
step() { printf '\n== %s\n' "$*"; }
warn() { printf '  ! %s\n' "$*"; }
die()  { printf '\nStopped: %s\n' "$*" >&2; exit 1; }

parts=(); lan=0; check=0; gpucheck=1; models=""
while [ $# -gt 0 ]; do
    case "$1" in
        levo|singer|rig|slicer) parts+=("$1") ;;
        puppet) parts+=(rig puppet) ;;          # Blender in the rig part writes puppet's results
        --lan) lan=1 ;;
        --check) check=1 ;;
        --no-gpu-check) gpucheck=0 ;;
        --models) models="${2:-}"; [ -n "$models" ] || die "--models needs a folder"; shift ;;
        -h|--help) sed -n '2,13s/^# \{0,1\}//p' "$0"; exit 0 ;;
        *) die "unknown option: $1 (parts: levo singer rig puppet slicer; options: --lan --models FOLDER --check --no-gpu-check)" ;;
    esac
    shift
done

# ---------------------------------------------------------------- .env: read and write one line
get_env() { [ -f .env ] && sed -n "s/^$1=//p" .env | tail -n1 || true; }
set_env() {    # the value goes through the environment, so no character in it is special
    (umask 077; : > .env.new)          # it holds passwords
    KEY="$1" VAL="$2" awk 'BEGIN { k = ENVIRON["KEY"]; v = ENVIRON["VAL"] }
        index($0, k "=") == 1 { if (!done) print k "=" v; done = 1; next } { print }
        END { if (!done) print k "=" v }' .env > .env.new
    cat .env.new > .env
    rm -f .env.new
}

# ---------------------------------------------------------------- 1. what this computer has
step "Checking this computer"
command -v docker >/dev/null || die "Docker is not installed. See https://docs.docker.com/engine/install/ and run this again."
docker info >/dev/null 2>&1 || die "Docker does not answer. Is it running, and may this user use it (sudo, or the docker group)?"
docker compose version >/dev/null 2>&1 || die "Docker Compose is missing. See https://docs.docker.com/compose/install/linux/"
say "  Docker $(docker version --format '{{.Server.Version}}'), $(docker compose version)"

gpu=0; cap=""
if [ "$gpucheck" = 1 ]; then
    smi="$(command -v nvidia-smi || true)"
    [ -n "$smi" ] || die "no NVIDIA driver found (nvidia-smi is missing). Media_Gen needs an NVIDIA card with 16 GB. To go on anyway: --no-gpu-check"
    list="$(CUDA_DEVICE_ORDER=PCI_BUS_ID nvidia-smi --query-gpu=index,name,memory.total,driver_version,compute_cap --format=csv,noheader,nounits)" \
        || die "nvidia-smi failed: $list"
    say "$list" | sed 's/^/  card /'
    want="$(get_env GPU_ID)"
    # the card already chosen in .env, else the one with the most memory
    if [ -n "$want" ] && say "$list" | grep -q "^$want,"; then row="$(say "$list" | grep "^$want,")"
    else row="$(say "$list" | sort -t, -k3,3nr | head -n1)"; fi
    IFS=, read -r gpu name mem driver cap <<<"$(say "$row" | sed 's/, */,/g')"
    say "  using card $gpu: $name, $(((mem + 512) / 1024)) GB, driver $driver"
    [ "$mem" -ge 15000 ] || warn "this card has less than 16 GB: many models will not fit"
    [ "${driver%%.*}" -ge 580 ] || die "the NVIDIA driver is $driver; PyTorch with CUDA 13 needs 580 or newer. Update the driver and run this again."
    awk -v c="$cap" 'BEGIN { exit !(c + 0 >= 7.5) }' || die "$name is too old for CUDA 13 (it needs an RTX 20 card or newer)."
    if awk -v c="$cap" 'BEGIN { exit !(c + 0 >= 12) }' && [[ " ${parts[*]-} " == *" rig "* ]]; then
        warn "the rig and puppet parts use PyTorch versions older than the RTX 50 cards: expect them not to work on this card"
    fi
    say "  asking Docker for the card (downloads a small test image the first time)..."
    if ! out="$(docker run --rm --gpus all ubuntu:24.04 nvidia-smi -L 2>&1)"; then
        say "$out" | tail -n 3 | sed 's/^/    /'
        die "containers cannot use the graphics card yet. Install the NVIDIA Container Toolkit, restart Docker and run this again:
  https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html"
    fi
    say "  containers can use the card"
fi
ram=$(( $(docker info --format '{{.MemTotal}}') / 1073741824 ))
say "  memory for Docker: $ram GB"
[ "$ram" -ge 30 ] || warn "that is little: pictures and sound may work, video needs about 64 GB in the computer"
free=$(df -Pk "$(docker info --format '{{.DockerRootDir}}' 2>/dev/null)" 2>/dev/null | awk 'NR==2 {print int($4/1048576)}' || true)
if [ -n "$free" ]; then
    say "  free disk space where Docker keeps its data: $free GB"
    [ "$free" -ge 100 ] || warn "the programs take about 40 GB and the models 20 to 300 GB: plan for more space (or --models FOLDER)"
fi
if [ "$check" = 1 ]; then say; say "This was only a check. Nothing was installed (Docker keeps the small ubuntu:24.04 test image)."; exit 0; fi

# ---------------------------------------------------------------- 2. the settings file
step "Settings (.env)"
new=0
if [ ! -f .env ]; then (umask 077; cp .env.example .env); chmod 600 .env; new=1; say "  made .env from .env.example"; else say "  keeping the .env that is here"; fi
if [ "$gpucheck" = 1 ] && [ "$new" = 1 ]; then set_env GPU_ID "$gpu"; set_env LEVO_CUDA_ARCH "${cap/./}"; fi
if [ -n "$models" ]; then
    [ "$new" = 1 ] || [ "$(get_env MODELS_DIR)" = "$models" ] || die "this install keeps its models elsewhere already; move the files yourself, then change MODELS_DIR in .env"
    mkdir -p "$models"; models="$(cd "$models" && pwd)"; set_env MODELS_DIR "$models"
    say "  models go to $models"
fi
port="$(get_env MEDIA_GEN_PORT)"; port="${port:-8190}"
if [ "$lan" = 1 ]; then
    ip="$(ip -4 route get 1.1.1.1 2>/dev/null | sed -n 's/.* src \([0-9.]*\).*/\1/p' | head -n1 || true)"
    [ -n "$ip" ] || ip="$(hostname -I 2>/dev/null | awk '{print $1}' || true)"
    [ -n "$ip" ] || die "could not find this computer's network address; fill in BIND_ADDRESS, PUBLIC_BASE_URL and ALLOWED_HOSTS in .env"
    key() { od -An -N12 -tx1 /dev/urandom | tr -d ' \n'; }
    [ -n "$(get_env GUI_PASSWORD)" ] || set_env GUI_PASSWORD "$(key)"
    [ -n "$(get_env MCP_TOKEN)" ] || set_env MCP_TOKEN "$(key)"
    set_env BIND_ADDRESS 0.0.0.0
    [ -n "$(get_env PUBLIC_BASE_URL)" ] || set_env PUBLIC_BASE_URL "http://$ip:$port"
    [ -n "$(get_env ALLOWED_HOSTS)" ] || set_env ALLOWED_HOSTS "localhost:*,127.0.0.1:*,media-mcp:*,host.docker.internal:*,$ip:*"
fi
for p in ${parts[@]+"${parts[@]}"}; do
    have="$(get_env COMPOSE_PROFILES)"
    case ",$have," in *",$p,"*) ;; *) set_env COMPOSE_PROFILES "${have:+$have,}$p" ;; esac
    case "$p" in
        levo)   set_env LEVO_URL http://levo:8191 ;;
        singer) set_env SINGER_URL http://singer:8197 ;;
        rig)    set_env RIG_URL http://rig:8198 ;;
        puppet) set_env PUPPET_URL http://puppet:8199 ;;
        slicer) set_env SLICER_URL http://slicer:8196 ;;
    esac
done
say "  optional parts: $(get_env COMPOSE_PROFILES | grep . || echo none)"
mkdir -p outputs

# ---------------------------------------------------------------- 3. build and start
step "Building and starting (the first time about 10 minutes, longer with optional parts)"
docker compose up -d --build || die "the build or the start failed; the reason is in the lines above. Run this again after fixing it."

step "Waiting for the console"
for i in $(seq 1 60); do
    curl -fsS -m 5 -o /dev/null "http://127.0.0.1:$port/" 2>/dev/null && break
    [ "$i" -lt 60 ] || { docker compose logs --tail 20 media-mcp; die "the console did not start; its last messages are above"; }
    sleep 3
done
say "  running: http://localhost:$port"

step "Waiting for ComfyUI"
say "  The first start downloads ComfyUI, PyTorch and the node packs: 20 to 60 minutes. It goes on in the"
say "  background if you close this window; run this again to see how far it is."
cport="$(get_env COMFYUI_PORT)"; cport="${cport:-8188}"
restarts() { docker inspect -f '{{.RestartCount}}' "$(docker compose ps -aq comfyui)" 2>/dev/null || echo 0; }
last=""; i=0; before="$(restarts)"
until curl -fsS -m 5 -o /dev/null "http://127.0.0.1:$cport/system_stats" 2>/dev/null; do
    line="$(docker compose logs --no-log-prefix --tail 400 comfyui 2>/dev/null | grep -E '^\[(boot|media-gen add-ons)\]' | tail -n1 || true)"
    if [ -n "$line" ] && [ "$line" != "$last" ]; then say "  $(date +%H:%M) $line"; last="$line"; fi
    i=$((i + 1))
    if [ $(($(restarts) - before)) -ge 3 ]; then docker compose logs --tail 30 comfyui; die "ComfyUI keeps stopping; its last messages are above"; fi
    [ "$i" -lt 1080 ] || die "ComfyUI is still not up after about three hours. Look at: docker compose logs comfyui"
    sleep 10
done
say "  ComfyUI is running"

step "Ready"
say "  Console:      $( [ "$lan" = 1 ] && get_env PUBLIC_BASE_URL || echo "http://localhost:$port")"
say "  MCP clients:  the same address with /mcp at the end"
if [ "$lan" = 1 ]; then say "  Console password: $(get_env GUI_PASSWORD)"; say "  MCP token:        $(get_env MCP_TOKEN)   (both are in .env)"; fi
say "  Next: no models are here yet. docs/INSTALL.md, \"First models\", says which to get and how."
