#!/usr/bin/env bash
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
base=ldm-discovery-bench100:d085
stage=ldmrl-dev-blackbox-stage:d085
docker build --pull=false -t "$stage" -f - "$root/src/ldm_rl/cases/dev_d085" <<'DOCKERFILE'
FROM ldm-discovery-bench100:d085
RUN rm -rf /opt/bench
DOCKERFILE
container=$(docker create --name ldmrl-dev-blackbox-flatten "$stage")
trap 'docker rm -f "$container" >/dev/null; docker image rm "$stage" >/dev/null' EXIT
changes=()
while IFS= read -r variable; do
  [[ -z $variable ]] || changes+=(--change "ENV $variable")
done < <(docker image inspect --format '{{range .Config.Env}}{{println .}}{{end}}' "$base")
workdir=$(docker image inspect --format '{{.Config.WorkingDir}}' "$base")
command=$(docker image inspect --format '{{json .Config.Cmd}}' "$base")
docker export "$container" | docker import "${changes[@]}" \
  --change "WORKDIR $workdir" --change "CMD $command" - ldmrl-blackbox:d085
docker build --pull=false -t ldmrl-dev-agent:d085 \
  -f "$root/src/ldm_rl/cases/dev_d085/agent.Dockerfile" "$root/src/ldm_rl/cases/dev_d085"
