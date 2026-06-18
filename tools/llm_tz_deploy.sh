#!/usr/bin/env bash
set -euo pipefail

usage() {
  cat <<'EOF'
Usage: tools/llm_tz_deploy.sh --policy-id ID --work-dir DIR --llama-cli PATH --host PATH --teec-lib-dir DIR [--reuse-installed-artifacts]

Installs the LLM-TZ runtime package and provisions the matching TA policy.

Installed runtime files:
  /opt/llm-tz/bin/
  /opt/llm-tz/lib/
  /opt/llm-tz/policies/<policy-id>/
  /usr/local/bin/llm-tz-run

Device credential:
  /etc/llm-tz/credentials/runner_auth.key
EOF
}

POLICY_ID=
WORK_DIR=
LLAMA_CLI=
LLAMA_PERPLEXITY=
LLM_TZ_HOST=
TEEC_LIB_DIR=
PREFIX=/opt/llm-tz
REUSE_INSTALLED_ARTIFACTS=0
SCRIPT_DIR="$(CDPATH= cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"

while (($#)); do
  case "$1" in
    --policy-id)
      POLICY_ID="${2:?missing --policy-id value}"
      shift 2
      ;;
    --work-dir)
      WORK_DIR="${2:?missing --work-dir value}"
      shift 2
      ;;
    --llama-cli)
      LLAMA_CLI="${2:?missing --llama-cli value}"
      shift 2
      ;;
    --llama-perplexity)
      LLAMA_PERPLEXITY="${2:?missing --llama-perplexity value}"
      shift 2
      ;;
    --host|--llm-tz-host)
      LLM_TZ_HOST="${2:?missing --host value}"
      shift 2
      ;;
    --teec-lib-dir)
      TEEC_LIB_DIR="${2:?missing --teec-lib-dir value}"
      shift 2
      ;;
    --prefix)
      PREFIX="${2:?missing --prefix value}"
      shift 2
      ;;
    --reuse-installed-artifacts)
      REUSE_INSTALLED_ARTIFACTS=1
      shift
      ;;
    --help|-h)
      usage
      exit 0
      ;;
    *)
      usage >&2
      exit 2
      ;;
  esac
done

if [[ -z "$POLICY_ID" || -z "$WORK_DIR" || -z "$LLAMA_CLI" || -z "$LLM_TZ_HOST" || -z "$TEEC_LIB_DIR" ]]; then
  usage >&2
  exit 2
fi
if [[ -z "$LLAMA_PERPLEXITY" ]]; then
  LLAMA_PERPLEXITY="$(dirname "$LLAMA_CLI")/llama-perplexity"
fi
if [[ ! "$POLICY_ID" =~ ^[A-Za-z0-9._-]+$ ]]; then
  echo "invalid policy id: $POLICY_ID" >&2
  exit 2
fi
if [[ "${EUID:-$(id -u)}" -ne 0 ]]; then
  sudo_args=(
    "$0"
    --policy-id "$POLICY_ID"
    --work-dir "$WORK_DIR"
    --llama-cli "$LLAMA_CLI"
    --llama-perplexity "$LLAMA_PERPLEXITY"
    --host "$LLM_TZ_HOST"
    --teec-lib-dir "$TEEC_LIB_DIR"
    --prefix "$PREFIX"
  )
  if [[ "$REUSE_INSTALLED_ARTIFACTS" == "1" ]]; then
    sudo_args+=(--reuse-installed-artifacts)
  fi
  exec sudo -- "${sudo_args[@]}"
fi

POLICY_SRC="$WORK_DIR/policy.json"
BIN_DIR="$PREFIX/bin"
LIB_DIR="$PREFIX/lib"
POLICY_DIR="$PREFIX/policies/$POLICY_ID"

for path in "$POLICY_SRC" "$LLAMA_CLI" "$LLAMA_PERPLEXITY" "$LLM_TZ_HOST"; do
  if [[ ! -e "$path" ]]; then
    echo "missing required file: $path" >&2
    exit 1
  fi
done
for path in "$LLAMA_CLI" "$LLAMA_PERPLEXITY" "$LLM_TZ_HOST"; do
  if [[ ! -x "$path" ]]; then
    echo "missing executable permission: $path" >&2
    exit 1
  fi
done

shopt -s nullglob
TEEC_LIBS=("$TEEC_LIB_DIR"/libteec.so*)
LLAMA_LIBS=("$(dirname "$LLAMA_CLI")"/*.so*)
shopt -u nullglob
if [[ ${#TEEC_LIBS[@]} -eq 0 ]]; then
  echo "missing libteec.so* in: $TEEC_LIB_DIR" >&2
  exit 1
fi

TMP_DIR="$(mktemp -d)"
trap 'rm -rf "$TMP_DIR"' EXIT
PROVISION_POLICY="$TMP_DIR/policy.json"

python3 - "$POLICY_SRC" "$PROVISION_POLICY" "$POLICY_ID" <<'PY'
import json
import os
import sys

src, dst, policy_id = sys.argv[1:4]
src = os.path.abspath(src)
base = os.path.dirname(src)
with open(src, "r", encoding="utf-8") as f:
    obj = json.load(f)

def resolve(ref):
    return ref if os.path.isabs(ref) else os.path.abspath(os.path.join(base, ref))

obj["policy_id"] = policy_id
for key in ("model", "runtime_meta", "secret_dir", "secret_manifest", "act_group_perm_manifest"):
    if key in obj:
        obj[key] = resolve(obj[key])

with open(dst, "w", encoding="utf-8") as f:
    json.dump(obj, f, indent=2)
    f.write("\n")
PY

mapfile -t POLICY_PATHS < <(python3 - "$PROVISION_POLICY" <<'PY'
import json
import os
import sys

policy = os.path.abspath(sys.argv[1])
base = os.path.dirname(policy)
with open(policy, "r", encoding="utf-8") as f:
    obj = json.load(f)

def resolve(ref):
    return ref if os.path.isabs(ref) else os.path.abspath(os.path.join(base, ref))

print(resolve(obj["model"]))
print(resolve(obj["runtime_meta"]))
PY
)
MODEL_SRC="${POLICY_PATHS[0]}"
META_SRC="${POLICY_PATHS[1]}"
MODEL_NAME="$(basename "$MODEL_SRC")"
META_NAME="$(basename "$META_SRC")"
POLICY_COMPLETE=1
if [[ ! -f "$MODEL_SRC" || ! -f "$META_SRC" ]]; then
  POLICY_COMPLETE=0
  if [[ "$REUSE_INSTALLED_ARTIFACTS" != "1" ]]; then
    [[ -f "$MODEL_SRC" ]] || echo "missing policy artifact: $MODEL_SRC" >&2
    [[ -f "$META_SRC" ]] || echo "missing policy artifact: $META_SRC" >&2
    echo "use --reuse-installed-artifacts to update runtime files while reusing installed policy artifacts" >&2
    exit 1
  fi

  if [[ ! -f "$POLICY_DIR/policy.json" ]]; then
    echo "cannot reuse installed artifacts: missing $POLICY_DIR/policy.json" >&2
    exit 1
  fi

  mapfile -t INSTALLED_POLICY_PATHS < <(python3 - "$POLICY_DIR/policy.json" <<'PY'
import json
import os
import sys

policy = os.path.abspath(sys.argv[1])
base = os.path.dirname(policy)
with open(policy, "r", encoding="utf-8") as f:
    obj = json.load(f)

def resolve(ref):
    return ref if os.path.isabs(ref) else os.path.abspath(os.path.join(base, ref))

print(resolve(obj["model"]))
print(resolve(obj["runtime_meta"]))
PY
)
  MODEL_SRC="${INSTALLED_POLICY_PATHS[0]}"
  META_SRC="${INSTALLED_POLICY_PATHS[1]}"
  MODEL_NAME="$(basename "$MODEL_SRC")"
  META_NAME="$(basename "$META_SRC")"

  for path in "$MODEL_SRC" "$META_SRC"; do
    if [[ ! -f "$path" ]]; then
      echo "cannot reuse installed artifact: $path" >&2
      exit 1
    fi
  done
  echo "reusing installed policy artifacts from $POLICY_DIR" >&2
fi

if ! getent group llmtz-runner >/dev/null; then
  groupadd --system llmtz-runner
fi
if ! id -u llmtz-runner >/dev/null 2>&1; then
  useradd --system --gid llmtz-runner --home-dir /nonexistent \
    --shell /usr/sbin/nologin llmtz-runner
fi
for group in video render; do
  if getent group "$group" >/dev/null; then
    usermod -a -G "$group" llmtz-runner
  fi
done

install -d -o root -g root -m 0755 /etc/llm-tz /usr/local/bin
install -d -o root -g llmtz-runner -m 0750 /etc/llm-tz/credentials

if [[ ! -f /etc/llm-tz/credentials/runner_auth.key ]]; then
  umask 027
  dd if=/dev/urandom of=/etc/llm-tz/credentials/runner_auth.key bs=32 count=1 status=none
fi
chown root:llmtz-runner /etc/llm-tz/credentials/runner_auth.key
chmod 0640 /etc/llm-tz/credentials/runner_auth.key

install -d -o root -g root -m 0755 "$BIN_DIR" "$LIB_DIR" "$PREFIX/policies" "$POLICY_DIR"
install -o root -g root -m 0755 "$LLAMA_CLI" "$BIN_DIR/llama-cli"
install -o root -g root -m 0755 "$LLAMA_PERPLEXITY" "$BIN_DIR/llama-perplexity"
install -o root -g root -m 0755 "$LLM_TZ_HOST" "$BIN_DIR/llm_tz_host"
install -o root -g root -m 0755 "$SCRIPT_DIR/llm_tz_run.sh" "$BIN_DIR/llm_tz_run.sh"
ln -sfn "$BIN_DIR/llm_tz_run.sh" /usr/local/bin/llm-tz-run

cp -a "${TEEC_LIBS[@]}" "$LIB_DIR"/
if [[ ${#LLAMA_LIBS[@]} -gt 0 ]]; then
  cp -a "${LLAMA_LIBS[@]}" "$LIB_DIR"/
fi
while IFS= read -r lib; do
  [[ -n "$lib" ]] || continue
  case "$lib" in
    /lib/*|/usr/lib/*)
      continue
      ;;
  esac
  cp -a "$lib" "$LIB_DIR"/
done < <(ldd "$LLAMA_CLI" | awk '/=> \// { print $3 }')
chown -h root:root "$LIB_DIR"/*.so*
find "$LIB_DIR" -type f -name '*.so*' -exec chmod 0644 {} \;

install -o root -g root -m 0644 "$MODEL_SRC" "$POLICY_DIR/$MODEL_NAME"
install -o root -g root -m 0644 "$META_SRC" "$POLICY_DIR/$META_NAME"

if [[ "$POLICY_COMPLETE" == "1" ]]; then
  python3 - "$PROVISION_POLICY" "$POLICY_DIR/policy.json" "$MODEL_NAME" "$META_NAME" <<'PY'
import json
import sys

src, dst, model_name, meta_name = sys.argv[1:5]
with open(src, "r", encoding="utf-8") as f:
    obj = json.load(f)
obj["model"] = model_name
obj["runtime_meta"] = meta_name
for key in (
    "secret_dir",
    "secret_dir_usage",
    "runtime_requires_secret_dir",
    "secret_manifest",
    "secret_manifest_sha256",
    "act_group_perm_manifest",
    "act_group_perm_manifest_sha256",
):
    obj.pop(key, None)
with open(dst, "w", encoding="utf-8") as f:
    json.dump(obj, f, indent=2)
    f.write("\n")
PY
  chown root:root "$POLICY_DIR/policy.json"
  chmod 0644 "$POLICY_DIR/policy.json"
else
  echo "keeping installed policy.json because work-dir policy artifacts are incomplete" >&2
fi

cat >/etc/llm-tz/runner.conf <<EOF
LLAMA_CLI=$BIN_DIR/llama-cli
TEEC_LIBRARY_PATH=$LIB_DIR
POLICY_DIR=$PREFIX/policies
DEFAULT_POLICY_ID=$POLICY_ID
EOF
chown root:root /etc/llm-tz/runner.conf
chmod 0644 /etc/llm-tz/runner.conf

python3 - "$POLICY_DIR/policy.json" <<'PY'
import hashlib
import json
import os
import sys

policy = os.path.abspath(sys.argv[1])
base = os.path.dirname(policy)
with open(policy, "r", encoding="utf-8") as f:
    obj = json.load(f)

def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()

for path_key, hash_key in (
    ("model", "public_model_sha256"),
    ("runtime_meta", "runtime_meta_sha256"),
):
    path = os.path.join(base, obj[path_key])
    actual = sha256_file(path)
    expected = obj[hash_key]
    if actual != expected:
        raise SystemExit(f"hash mismatch for {path_key}: expected={expected} actual={actual}")
PY

if [[ "$POLICY_COMPLETE" == "1" ]]; then
  env LD_LIBRARY_PATH="$LIB_DIR" "$BIN_DIR/llm_tz_host" provision-policy "$PROVISION_POLICY"
else
  echo "skipping TA policy provision because installed policy artifacts were reused" >&2
fi

runuser -u llmtz-runner -- env -i \
  HOME=/nonexistent \
  PATH=/usr/bin:/bin \
  LD_LIBRARY_PATH="$LIB_DIR" \
  "$BIN_DIR/llm_tz_host" policy-session-selftest "$POLICY_DIR/policy.json"

echo "deployed LLM-TZ policy '$POLICY_ID'"
echo "run: /usr/local/bin/llm-tz-run --mode tee --policy-id $POLICY_ID --prompt 'Hello' -n 64"
