#!/usr/bin/env bash
# Start/stop/check the project's local Neo4j server (no root needed).
# Usage: ./neo4j.sh start | stop | status
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
ENV_PREFIX="${CONDA_PREFIX_HRP:-$HOME/miniconda3/envs/hrp-kg}"
if [ -x "$ENV_PREFIX/lib/jvm/bin/java" ]; then export JAVA_HOME="$ENV_PREFIX/lib/jvm"; else export JAVA_HOME="$ENV_PREFIX"; fi
exec "$HERE/tools/neo4j/bin/neo4j" "${1:-status}"
