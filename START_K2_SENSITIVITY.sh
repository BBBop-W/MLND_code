#!/usr/bin/env bash
# Install the K=2 study once and dispatch both method queues in a new directory.
set -Eeuo pipefail
repo=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
release=MLND_X10_K2_SENSITIVITY_2H
batch="$repo/outputs/$release"
expected=39f3bcea7c9ab51b7d572ba22e69ac1386b1a3ae722d7308b3886e575c965234
bundle=${MLND_K2_BUNDLE:-"$repo/$release.tar.gz"}
[[ $(uname -s) == Linux ]] || { echo 'Run this launcher on the Linux solver server.' >&2; exit 2; }
umask 077
action=${1:---start}
case "$action" in
    --start|--status|--report|--verify|--install|--resume) ;;
    *) echo 'Usage: bash START_K2_SENSITIVITY.sh [--start|--status|--report|--verify|--install|--resume [--retry-failed]]' >&2; exit 2 ;;
esac
if (( $# > 1 )) && [[ $action != --resume || $# != 2 || $2 != --retry-failed ]]; then
    echo 'Only --resume accepts --retry-failed.' >&2; exit 2
fi
mkdir -p "$repo/outputs"
if [[ $action == --status || $action == --report ]]; then
    [[ -f "$batch/.installed_release_sha256" ]] || { echo 'The new K=2 batch is not installed yet.'; exit 1; }
    [[ $action != --status || ! -f "$batch/launch.log" ]] || tail -n 6 -- "$batch/launch.log"
    exec bash "$batch/START_K2.sh" "$action"
fi
(
    flock -x 8
    if [[ -e "$batch" ]]; then
        [[ -f "$batch/.installed_release_sha256" && "$(<"$batch/.installed_release_sha256")" == "$expected" ]] || {
            echo "Different or incomplete existing installation: $batch" >&2; exit 2;
        }
    else
        [[ -f "$bundle" ]] || { echo "Private experiment bundle required: $bundle" >&2; exit 2; }
        actual=$(sha256sum -- "$bundle")
        [[ ${actual%% *} == "$expected" ]] || { echo 'Private bundle SHA-256 mismatch.' >&2; exit 2; }
        stage=$(mktemp -d "$repo/outputs/.install-k2-XXXXXXXX")
        trap 'rm -rf -- "$stage"' EXIT
        tar -xzf "$bundle" --no-same-owner -C "$stage"
        [[ -f "$stage/START_K2.sh" && -f "$stage/suite.json" && -d "$stage/inputs" && ! -e "$stage/results" ]]
        printf '%s\n' "$expected" > "$stage/.installed_release_sha256"
        mv -T -- "$stage" "$batch"
        trap - EXIT
        echo "Installed private batch at $batch"
    fi
) 8>"$repo/outputs/.k2-sensitivity-install.lock"
if [[ $action == --install ]]; then exit 0; fi
if [[ $action == --verify ]]; then exec bash "$batch/START_K2.sh" --verify; fi
if [[ $action == --start && ( -e "$batch/results/benders_cg" || -e "$batch/results/full_path" ) ]]; then
    echo "Existing batch detected. Use --status or --resume." >&2; exit 2
fi
# Prevent two detached launchers including during the build and preflight.
exec 7>"$batch/.k2-launch.lock"
flock -n 7 || { echo "A K=2 launcher is already active at $batch"; exit 0; }
args=("$action")
if (( $# == 2 )); then args+=("$2"); fi
nohup bash "$batch/START_K2.sh" "${args[@]}" >> "$batch/launch.log" 2>&1 < /dev/null &
pid=$!
echo "K=2 launcher PID $pid. Check bash START_K2_SENSITIVITY.sh --status"
sleep 1
if ! kill -0 "$pid" 2>/dev/null; then tail -n 20 "$batch/launch.log"; wait "$pid"; fi
