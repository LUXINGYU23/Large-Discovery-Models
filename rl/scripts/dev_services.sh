#!/usr/bin/env bash
set -euo pipefail
# Local development only. Override ports and data directory to avoid collisions.
base=${LDMRL_SERVICES_DIR:-${XDG_STATE_HOME:-$HOME/.local/state}/ldm-rl/dev-services}
pg_port=${LDMRL_PG_PORT:-25432}
s3_port=${LDMRL_S3_PORT:-29000}
pg_image=${LDMRL_POSTGRES_IMAGE:-postgres:16}
s3_image=${LDMRL_S3_IMAGE:-minio/minio:latest}
case ${1:-start} in
  start)
    mkdir -p "$base/pg" "$base/s3"
    docker run -d --name ldmrl-store-postgres -p "127.0.0.1:$pg_port:5432" \
      -e POSTGRES_USER=ldmrl -e POSTGRES_PASSWORD=ldmrl-dev -e POSTGRES_DB=ldmrl \
      --user "$(id -u):$(id -g)" -v "$base/pg:/var/lib/postgresql/data" "$pg_image"
    docker run -d --name ldmrl-store-s3 -p "127.0.0.1:$s3_port:9000" \
      -e MINIO_ROOT_USER=ldmrl-dev -e MINIO_ROOT_PASSWORD=ldmrl-dev-secret \
      --user "$(id -u):$(id -g)" -v "$base/s3:/data" "$s3_image" server /data
    ;;
  stop) docker rm -f ldmrl-store-postgres ldmrl-store-s3 ;;
  *) echo "usage: $0 [start|stop]" >&2; exit 2 ;;
esac
