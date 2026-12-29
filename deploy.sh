#!/usr/bin/env bash
# Rebuild and restart Media_Gen containers after unpacking a release here.
#
#   tar xzf media-gen-vX.tar.gz && bash deploy.sh            # media-mcp only (most releases)
#   bash deploy.sh mcp rig                                   # also the rig service
#   bash deploy.sh mcp comfyui                               # also the ComfyUI image (entrypoint changes)
#   bash deploy.sh addons                                    # copy and install the ComfyUI add-on node packs
#   bash deploy.sh all                                       # mcp, rig, comfyui, levo, singer, puppet, slicer, then addons
#
# Run it from the folder the release was unpacked in. An install made with install.sh or install.bat has a .env here: its own
# compose.yaml is used then (5.68.0). Otherwise the compose file and project default to the TrueNAS app's;
# set MG_COMPOSE and MG_PROJECT to use others. The CHANGELOG entry of each release says which parts changed.
set -euo pipefail
cd "$(dirname "$0")"
TRUENAS=/mnt/.ix-apps/app_configs/media-gen/versions/1.0.0/templates/rendered/docker-compose.yaml
own=0
if [ -z "${MG_COMPOSE:-}" ] && [ ! -f "$TRUENAS" ] && [ -f compose.yaml ] && [ -f .env ]; then own=1; fi
if [ "$own" = 1 ]; then COMPOSE=compose.yaml; PROJECT="${MG_PROJECT:-media-gen}"
else COMPOSE="${MG_COMPOSE:-$TRUENAS}"; PROJECT="${MG_PROJECT:-ix-media-gen}"; fi
dc() { docker compose -p "$PROJECT" -f "$COMPOSE" "$@"; }

[ -f "$COMPOSE" ] || { echo "compose file not found: $COMPOSE (set MG_COMPOSE)"; exit 1; }
want=("$@")
[ ${#want[@]} -eq 0 ] && want=(mcp)
if [ "${want[0]}" = "all" ]; then want=(mcp rig comfyui levo singer puppet slicer addons); fi

declare -A image=([mcp]="foundry/media-mcp:local mcp/build" [rig]="foundry/rig:local rig"
                  [comfyui]="foundry/comfyui:local comfyui" [levo]="foundry/levo:local levo"
                  [singer]="foundry/singer:local singer" [puppet]="foundry/puppet:local puppet"
                  [slicer]="foundry/slicer:local slicer")
declare -A service=([mcp]=media-mcp [rig]=rig [comfyui]=comfyui [levo]=levo [singer]=singer [puppet]=puppet [slicer]=slicer)

services=()
addons=0
alone=0
for part in "${want[@]}"; do
    if [ "$part" = "addons" ]; then addons=1; continue; fi
    [ -n "${image[$part]:-}" ] || { echo "unknown part: $part (mcp rig comfyui levo singer puppet slicer addons all)"; exit 1; }
    read -r tag dir <<<"${image[$part]}"
    [ -d "$dir" ] || { echo "skipping $part: no $dir folder in this release"; continue; }
    echo "== building $tag from $dir"
    # 5.69.0: the slicer needs no card, folder or port, so an app whose YAML does not list it gets it beside the app
    if [ "$part" = "slicer" ] && ! dc --profile slicer config --services 2>/dev/null | grep -qx slicer; then
        docker build -t "$tag" "$dir"
        alone=1
        continue
    fi
    if [ "$own" = 1 ]; then dc build "${service[$part]}"; else docker build -t "$tag" "$dir"; fi
    services+=("${service[$part]}")
done
if [ ${#services[@]} -gt 0 ]; then
    echo "== restarting ${services[*]}"
    dc up -d --force-recreate --no-deps "${services[@]}"
fi
if [ "$alone" = 1 ]; then
    net="$(docker inspect -f '{{range $k, $v := .NetworkSettings.Networks}}{{$k}}{{"\n"}}{{end}}' "$(dc ps -q media-mcp)" | head -n1)"
    [ -n "$net" ] || { echo "the network of media-mcp was not found: start the app first"; exit 1; }
    echo "== starting media-slicer beside the app (network $net)"
    docker rm -f media-slicer >/dev/null 2>&1 || true
    docker run -d --name media-slicer --restart unless-stopped --network "$net" --network-alias slicer foundry/slicer:local >/dev/null
    echo "   first time: in the console, Settings, Addresses of the other services, set Slicer to http://slicer:8196"
fi
if [ "$addons" = 1 ]; then
    echo "== installing the ComfyUI add-ons"
    dc cp comfyui/addons/. comfyui:/data/media-gen-addons/
    dc exec -T comfyui bash /data/media-gen-addons/install.sh
    dc restart comfyui
fi
grep -m1 -o 'SERVER_VERSION = "[^"]*"' mcp/build/server.py 2>/dev/null | sed 's/SERVER_VERSION = /== this release: /'
echo "== done"
