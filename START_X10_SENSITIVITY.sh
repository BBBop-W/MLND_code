#!/usr/bin/env bash
# Install the separately transferred frozen batch once; keep its results across pulls.
set -Eeuo pipefail
repo=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
release=MLND_X10_K1_2H_20261202
expected=bd0839a998002fc3126df23a961157dc22cbd264c7cbe05c17ebfe7811a9cee7
previous="$repo/outputs/$release"
batch="${previous}_parallel16"
bundle=${MLND_X10_BUNDLE:-"$repo/$release.tar.gz"}
action=${1:---start}
case "$action" in
    --start|--resume|--status|--report|--verify) ;;
    *) echo "Usage: bash START_X10_SENSITIVITY.sh [--start|--status|--report|--verify|--resume [--retry-failed]]" >&2; exit 2 ;;
esac
if (( $# > 1 )) && [[ "$action" != --resume || $# != 2 || "$2" != --retry-failed ]]; then
    echo 'Only --resume accepts the additional --retry-failed flag.' >&2
    exit 2
fi
if [[ ! -d "$batch" ]]; then
    if [[ "$action" == --status || "$action" == --report ]]; then
        echo "Batch has not been installed at $batch" >&2
        exit 1
    fi
    mkdir -p "$repo/outputs"
    staging=$(mktemp -d "${batch}.XXXXXXXX")
    trap 'rm -rf -- "$staging"' EXIT
    if [[ -f "$bundle" ]]; then
        actual=$(sha256sum -- "$bundle"); actual=${actual%% *}
        [[ "$actual" == "$expected" ]] || { echo 'Frozen bundle SHA-256 mismatch.' >&2; exit 2; }
        tar -xzf "$bundle" -C "$staging"
    elif [[ -f "$previous/.installed_bundle_sha256" && "$(<"$previous/.installed_bundle_sha256")" == "$expected" ]]; then
        # Reuse the installed inputs and code. Keep each run's results and locks in place.
        cp -R -- "$previous"/{inputs,source,runner,provenance,scripts,START_2H.sh,SENSITIVITY_MATRIX.csv,difference_audit.json,input_inspection.json,scenarios.json,suite.json} "$staging/"
    else
        echo "Copy $release.tar.gz into $repo or set MLND_X10_BUNDLE to its path." >&2
        exit 2
    fi
    (
        cd "$staging"
        sha256sum -c >/dev/null <<'SHA256'
2cd28957a11201fe4fda6b2f0621457f25b49373801b52d29c3ecd0807fdd4b9  suite.json
5b51db2f25409867d6b716c5058b13b7f710432419cc4729a4ee9f21861b4cd0  runner/server_suite.py
SHA256
        patch -f -p1 < "$repo/scripts/x10_parallel16.patch"
    )
    [[ -f "$staging/START_2H.sh" && -f "$staging/suite.json" ]]
    printf '%s\n' "$expected" > "$staging/.installed_bundle_sha256"
    mv -T -- "$staging" "$batch"
    trap - EXIT
fi
[[ -f "$batch/.installed_bundle_sha256" && "$(<"$batch/.installed_bundle_sha256")" == "$expected" ]] ||
    { echo "Existing experiment at $batch has a different or incomplete bundle." >&2; exit 2; }
cd -- "$batch"
export MLND_MAX_PARALLEL=8  # Eight single-thread jobs per method.
case "$action" in
    --status)
        if [[ -f launch.log ]]; then tail -n 5 -- launch.log; fi
        exec bash START_2H.sh --status ;;
    --report)
        for env_dir in "${MLND_ENV_PREFIX:-}" "$repo/outputs/server_environment" "$repo/outputs/server_cplex_environment"; do
            if [[ -n "$env_dir" && -x "$env_dir/bin/python" ]]; then
                exec "$env_dir/bin/python" scripts/report_pairs.py
            fi
        done
        exec python3 scripts/report_pairs.py ;;
    --verify) exec bash START_2H.sh --verify ;;
esac
args=()
if [[ "$action" == --resume ]]; then args=("$@"); fi
nohup bash START_2H.sh "${args[@]}" >> launch.log 2>&1 < /dev/null &
pid=$!
echo "Startup PID $pid; build and submission log: $batch/launch.log"
sleep 1
if ! kill -0 "$pid" 2>/dev/null; then
    tail -n 20 -- launch.log
    wait "$pid"
fi
