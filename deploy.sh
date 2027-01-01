#!/usr/bin/env bash
# Rebuild and restart Media_Gen containers after unpacking a release here.
#
#   tar xzf media-gen-vX.tar.gz && bash deploy.sh            # media-mcp only (most releases)
#   bash deploy.sh mcp rig                                   # also the rig service
#   bash deploy.sh mcp comfyui                               # also the ComfyUI image (entrypoint changes)
#   bash deploy.sh addons                                    # copy and install the ComfyUI add-on node packs
#   bash deploy.sh all                                       # mcp, rig, comfyui, levo, singer, puppet, slicer, then addons
#   bash deploy.sh back                                      # media-mcp as it was before the last deploy (add parts as above)
#
# Before a restart (5.74.0) it saves settings, voices, characters and the job list to backups/, and looks for running jobs. With jobs
# running it asks; --wait waits for them, --now restarts at once (the jobs go on, or start again, after the restart). Keys are not in the
# backup. The image that ran before keeps the tag "previous", which is what "back" starts.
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
want=(); when=ask; back=0
for a in "$@"; do
    case "$a" in
        --wait) when=wait ;;
        --now) when=now ;;
        back) back=1 ;;
        *) want+=("$a") ;;
    esac
done
[ ${#want[@]} -eq 0 ] && want=(mcp)
if [ "${want[0]}" = "all" ]; then want=(mcp rig comfyui levo singer puppet slicer addons); fi

declare -A image=([mcp]="foundry/media-mcp:local mcp/build" [rig]="foundry/rig:local rig"
                  [comfyui]="foundry/comfyui:local comfyui" [levo]="foundry/levo:local levo"
                  [singer]="foundry/singer:local singer" [puppet]="foundry/puppet:local puppet"
                  [slicer]="foundry/slicer:local slicer")
declare -A service=([mcp]=media-mcp [rig]=rig [comfyui]=comfyui [levo]=levo [singer]=singer [puppet]=puppet [slicer]=slicer)

# ids of the jobs that run now, one per line; nothing when media-mcp is not up
running() {
    dc exec -T media-mcp python -c '
import json, os, pathlib
for p in pathlib.Path(os.environ.get("STATE_DIR", "/state"), "jobs").glob("*.json"):
    try:
        j = json.loads(p.read_text())
    except (OSError, ValueError):
        continue
    if j.get("status") == "running" and not j.get("parent"):
        print(j["id"])' 2>/dev/null </dev/null || true
}

save_state() {
    local f
    mkdir -p backups && chmod 700 backups
    f="backups/state-$(date +%Y%m%d-%H%M%S).tar.gz"
    # models, pictures and work files stay out (large, or made again), keys too; tar answers 1 when a file changed while it was read
    if (umask 077; dc exec -T media-mcp sh -c 'cd "${STATE_DIR:-/state}" && { tar czf - --exclude=./models --exclude=./work --exclude=./tmp \
            --exclude=./thumbs --exclude=./uploads --exclude=./bench --exclude=./assembly --exclude=./playthrough --exclude=./secrets \
            --exclude=./ui_secret --exclude=./private/*/refs . 2>/dev/null; [ $? -le 1 ]; }' </dev/null >"$f") && gzip -t "$f" 2>/dev/null; then
        echo "== saved settings, voices and the job list to $f ($(du -h "$f" | cut -f1))"
        # the five newest stay
        find backups -maxdepth 1 -name 'state-*.tar.gz' | sort -r | tail -n +6 | while IFS= read -r old; do rm -f -- "$old"; done
    else
        rm -f -- "$f"
        echo "== no backup of the settings: media-mcp is not running, or its disk is full"
    fi
}

before_restart() {
    local ids n answer left now i
    ids="$(running)"
    n=$(printf '%s' "$ids" | grep -c . || true)
    if [ "$n" -gt 0 ]; then
        answer=$when
        if [ "$answer" = ask ]; then
            echo "== $n job(s) running. After a restart they go on, or start again from their last step."
            if [ -t 0 ]; then
                read -r -p "   w = wait for them, r = restart now, anything else = stop here: " answer
            else
                echo "   nothing was restarted. Run it again with --wait or --now"; exit 2
            fi
        fi
        case "$answer" in
            w|W|wait)
                echo "== waiting for $n job(s); Ctrl+C stops the wait, nothing is restarted then"
                while :; do
                    left=0; now="$(running)"
                    for i in $ids; do if grep -qx "$i" <<<"$now"; then left=$((left + 1)); fi; done
                    [ "$left" -eq 0 ] && break
                    sleep 15
                done ;;
            r|R|now) ;;
            *) echo "   stopped; nothing was restarted. The new image is built: run the same command when the jobs are done"; exit 2 ;;
        esac
    fi
    save_state
}

# keep the image that is replaced under the tag "previous"
image_id() { docker image inspect -f '{{.Id}}' "$1" 2>/dev/null || true; }
keep_previous() {       # tag, id before the build
    if [ -n "$2" ] && [ "$2" != "$(image_id "$1")" ]; then docker tag "$2" "${1%:*}:previous"; fi
}

services=()
addons=0
alone=0
backs=()
for part in "${want[@]}"; do
    if [ "$part" = "addons" ]; then addons=1; continue; fi
    [ -n "${image[$part]:-}" ] || { echo "unknown part: $part (mcp rig comfyui levo singer puppet slicer addons all)"; exit 1; }
    read -r tag dir <<<"${image[$part]}"
    if [ "$back" = 1 ]; then
        old="$(image_id "${tag%:*}:previous")"; new="$(image_id "$tag")"
        [ -n "$old" ] || { echo "$part: no earlier image is kept here"; exit 1; }
        backs+=("$tag $old $new")
        if [ "$part" = "slicer" ] && ! dc --profile slicer config --services 2>/dev/null | grep -qx slicer; then alone=1; else services+=("${service[$part]}"); fi
        continue
    fi
    [ -d "$dir" ] || { echo "skipping $part: no $dir folder in this release"; continue; }
    echo "== building $tag from $dir"
    was="$(image_id "$tag")"
    # 5.69.0: the slicer needs no card, folder or port, so an app whose YAML does not list it gets it beside the app
    if [ "$part" = "slicer" ] && ! dc --profile slicer config --services 2>/dev/null | grep -qx slicer; then
        docker build -t "$tag" "$dir"
        keep_previous "$tag" "$was"
        alone=1
        continue
    fi
    if [ "$own" = 1 ]; then dc build "${service[$part]}"; else docker build -t "$tag" "$dir"; fi
    keep_previous "$tag" "$was"
    services+=("${service[$part]}")
done
if [ "$back" = 1 ] && [ "$addons" = 1 ]; then echo "back does not cover the add-ons"; exit 1; fi
if [ ${#services[@]} -gt 0 ] || [ "$alone" = 1 ] || [ "$addons" = 1 ]; then before_restart; fi
for b in "${backs[@]:+${backs[@]}}"; do        # the two change places, so a second "back" returns to the newer one
    read -r tag old new <<<"$b"
    docker tag "$old" "$tag"
    if [ -n "$new" ]; then docker tag "$new" "${tag%:*}:previous"; fi
    echo "== $tag is the earlier image again"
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
[ "$back" = 1 ] || grep -m1 -o 'SERVER_VERSION = "[^"]*"' mcp/build/server.py 2>/dev/null | sed 's/SERVER_VERSION = /== this release: /'
echo "== done"
