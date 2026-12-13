#!/usr/bin/env bash
# Archive HEAD, version the private Kaggle source dataset, push the kernel,
# poll until it finishes, and download outputs to artifacts/kaggle/<ts>/.
# Usage: scripts/kaggle_run.sh [--smoke]
# Requires the OSM graph dataset sreeharshak101/nyc-taxi-eta-osm-graph to
# exist already (built once via scripts/build_graph_dataset.sh).
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$REPO_ROOT"

if [[ -n "$(git status --porcelain)" ]] || ! git rev-parse --verify HEAD >/dev/null 2>&1; then
  echo "Benchmark requires a clean Git checkout at a committed revision." >&2
  exit 1
fi

KAGGLE_BIN="${KAGGLE_BIN:-$HOME/.local/bin/kaggle}"
PROPAGATION_WAIT="${KAGGLE_PROPAGATION_WAIT:-300}"
SMOKE=0
if [ "${1:-}" = "--smoke" ]; then
  SMOKE=1
fi
META="${KAGGLE_META:-}"
if [ -z "$META" ]; then
  if [ "$SMOKE" -eq 1 ]; then
    META="kaggle_smoke/kernel-metadata.json"
  else
    META="kaggle/kernel-metadata.json"
  fi
fi
KERNEL_ID="$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["id"])' "$META")"
SOURCES="$(python3 -c 'import json,sys; print(" ".join(json.load(open(sys.argv[1]))["dataset_sources"]))' "$META")"
SRC_DATASET="$(echo "$SOURCES" | awk '{print $1}')"
SRC_TITLE="$(basename "$SRC_DATASET")"
TS="$(date +%Y%m%d-%H%M%S)"
OUT_DIR="artifacts/kaggle/${TS}"

DIGEST="$(find src tests kaggle kaggle_smoke pyproject.toml README.md LICENSE -type f \
  ! -name '.DS_Store' ! -path '*/__pycache__/*' ! -path '*/.venv/*' \
  ! -path '*/.pytest_cache/*' -print0 2>/dev/null \
  | sort -z | xargs -0 shasum -a 256 | shasum -a 256 | awk '{print $1}')"
GIT_SHA=""
if [ -d .git ]; then
  GIT_SHA="$(git rev-parse HEAD 2>/dev/null || true)"
fi
SHA="${GIT_SHA:-$DIGEST}"

TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT

mkdir -p "$TMP/ds"
for item in src tests kaggle kaggle_smoke pyproject.toml README.md LICENSE; do
  if [ -e "$item" ]; then
    mkdir -p "$TMP/ds/$(dirname "$item")"
    cp -R "$item" "$TMP/ds/$item"
  fi
done
find "$TMP/ds" -name '.DS_Store' -delete
find "$TMP/ds" -type d -name '__pycache__' -exec rm -rf {} + 2>/dev/null || true

cat > "$TMP/ds/dataset-metadata.json" <<EOF
{"title": "${SRC_TITLE}", "id": "${SRC_DATASET}", "licenses": [{"name": "other"}]}
EOF
cat > "$TMP/ds/run_info.json" <<EOF
{"git_sha": "${GIT_SHA:-unknown}", "source_digest": "${DIGEST}", "created_at": "$(date -u +%Y-%m-%dT%H:%M:%SZ)"}
EOF

if "$KAGGLE_BIN" datasets status "$SRC_DATASET" >/dev/null 2>&1; then
  echo "versioning existing dataset $SRC_DATASET"
  "$KAGGLE_BIN" datasets version -p "$TMP/ds" -m "src ${SHA:0:12}" -r tar -q
else
  echo "creating dataset $SRC_DATASET"
  "$KAGGLE_BIN" datasets create -p "$TMP/ds" -r tar -q
fi

# Wait for the dataset version to finish processing.
READY=0
for _ in $(seq 1 60); do
  STATUS="$("$KAGGLE_BIN" datasets status "$SRC_DATASET" 2>/dev/null || echo unknown)"
  echo "dataset $SRC_DATASET status: $STATUS"
  case "$STATUS" in
    *ready*|*complete*) READY=1; break ;;
  esac
  sleep 10
done
if [ "$READY" -ne 1 ]; then
  echo "error: dataset $SRC_DATASET did not become ready" >&2
  exit 1
fi

sleep "$PROPAGATION_WAIT"

echo "pushing kernel $KERNEL_ID"
PUSH_DIR="$(dirname "$META")"
"$KAGGLE_BIN" kernels push -p "$PUSH_DIR"

# Poll kernel status until a terminal state; bounded by the loop count.
TERMINAL=""
for _ in $(seq 1 720); do
  STATUS="$("$KAGGLE_BIN" kernels status "$KERNEL_ID" 2>&1 || echo "status-poll-error")"
  echo "kernel status: $STATUS"
  case "$STATUS" in
    *COMPLETE*|*ERROR*|*CANCEL*) TERMINAL="$STATUS"; break ;;
  esac
  sleep 60
done

mkdir -p "$OUT_DIR"
echo "downloading kernel output to $OUT_DIR"
"$KAGGLE_BIN" kernels output "$KERNEL_ID" -p "$OUT_DIR"

# Guard against the dataset-version race: the run must reflect HEAD.
MANIFEST="$OUT_DIR/benchmark/manifest.json"
[[ -f "$MANIFEST" ]] || { echo "Missing benchmark manifest: $TERMINAL" >&2; exit 1; }
if [ -f "$MANIFEST" ]; then
  RUN_SHA="$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1])).get("git_sha",""))' "$MANIFEST")"
  if [ "$RUN_SHA" != "$SHA" ]; then
    echo "error: run manifest git_sha=$RUN_SHA does not match HEAD $SHA" >&2
    exit 1
  fi
fi

case "$TERMINAL" in
  *COMPLETE*) ;;
  *)
    echo "error: kernel did not complete (status: ${TERMINAL:-poll-timeout})" >&2
    exit 1
    ;;
esac

echo "done: kernel=$KERNEL_ID sha=$SHA out=$OUT_DIR"
