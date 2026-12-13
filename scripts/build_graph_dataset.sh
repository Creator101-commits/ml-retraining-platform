#!/usr/bin/env bash
# One-off: build the OSM graph dataset via the kaggle_graph kernel, then
# create the private dataset sreeharshak101/nyc-taxi-eta-osm-graph from its
# output. Run once before the first benchmark/smoke kernel.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$REPO_ROOT"

if [[ -n "$(git status --porcelain)" ]] || ! git rev-parse --verify HEAD >/dev/null 2>&1; then
  echo "Benchmark requires a clean Git checkout at a committed revision." >&2
  exit 1
fi

KAGGLE_BIN="${KAGGLE_BIN:-$HOME/.local/bin/kaggle}"
PROPAGATION_WAIT="${KAGGLE_PROPAGATION_WAIT:-300}"
META="kaggle_graph/kernel-metadata.json"
KERNEL_ID="$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["id"])' "$META")"
SOURCES="$(python3 -c 'import json,sys; print(" ".join(json.load(open(sys.argv[1]))["dataset_sources"]))' "$META")"
SRC_DATASET="$(echo "$SOURCES" | awk '{print $1}')"
SRC_TITLE="$(basename "$SRC_DATASET")"
DATASET_ID="sreeharshak101/nyc-taxi-eta-osm-graph"
TS="$(date +%Y%m%d-%H%M%S)"
OUT_DIR="artifacts/kaggle/${TS}-graph"

DIGEST="$(find src tests kaggle kaggle_graph pyproject.toml README.md LICENSE -type f \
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
for item in src tests kaggle kaggle_graph pyproject.toml README.md LICENSE; do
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
  "$KAGGLE_BIN" datasets version -p "$TMP/ds" -m "src ${SHA:0:12}" -r tar -q
else
  "$KAGGLE_BIN" datasets create -p "$TMP/ds" -r tar -q
fi

READY=0
for _ in $(seq 1 60); do
  STATUS="$("$KAGGLE_BIN" datasets status "$SRC_DATASET" 2>/dev/null || echo unknown)"
  echo "dataset $SRC_DATASET status: $STATUS"
  case "$STATUS" in
    *ready*|*complete*) READY=1; break ;;
  esac
  sleep 10
done
[ "$READY" -eq 1 ] || { echo "error: src dataset not ready" >&2; exit 1; }
sleep "$PROPAGATION_WAIT"

echo "pushing graph kernel $KERNEL_ID"
"$KAGGLE_BIN" kernels push -p "$(dirname "$META")"

TERMINAL=""
for _ in $(seq 1 360); do
  STATUS="$("$KAGGLE_BIN" kernels status "$KERNEL_ID" 2>&1 || echo "status-poll-error")"
  echo "kernel status: $STATUS"
  case "$STATUS" in
    *COMPLETE*|*ERROR*|*CANCEL*) TERMINAL="$STATUS"; break ;;
  esac
  sleep 60
done
case "$TERMINAL" in
  *COMPLETE*) ;;
  *) echo "error: graph kernel did not complete (${TERMINAL:-timeout})" >&2; exit 1 ;;
esac

mkdir -p "$OUT_DIR"
"$KAGGLE_BIN" kernels output "$KERNEL_ID" -p "$OUT_DIR"

# The kernel writes graph_dataset/ under /kaggle/working; the download may
# nest it. Locate the payload dir.
PAYLOAD=""
for cand in "$OUT_DIR/graph_dataset" "$OUT_DIR"/*/graph_dataset; do
  if [ -f "$cand/nyc_drive_graph.graphml" ]; then PAYLOAD="$cand"; break; fi
done
if [ -z "$PAYLOAD" ]; then
  echo "error: graphml payload not found under $OUT_DIR" >&2
  find "$OUT_DIR" -maxdepth 3 -type f | head -20 >&2
  exit 1
fi

mkdir -p "$TMP/dsgraph"
cp "$PAYLOAD"/* "$TMP/dsgraph"/
cat > "$TMP/dsgraph/dataset-metadata.json" <<EOF
{"title": "nyc-taxi-eta-osm-graph", "id": "${DATASET_ID}", "licenses": [{"name": "other"}]}
EOF

if "$KAGGLE_BIN" datasets status "$DATASET_ID" >/dev/null 2>&1; then
  echo "versioning existing dataset $DATASET_ID"
  "$KAGGLE_BIN" datasets version -p "$TMP/dsgraph" -m "osm graph ${SHA}" -r zip -q
else
  echo "creating dataset $DATASET_ID"
  "$KAGGLE_BIN" datasets create -p "$TMP/dsgraph" -r zip -q
fi

echo "done: graph dataset=$DATASET_ID out=$OUT_DIR"
