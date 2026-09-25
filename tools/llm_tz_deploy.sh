#!/usr/bin/env bash
set -euo pipefail

if [[ $# != 1 ]]; then
  echo "Usage: sudo tools/llm_tz_deploy.sh OFFLINE_PACKAGE_DIR" >&2
  exit 2
fi

SCRIPT_DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
REPO_ROOT=$(CDPATH= cd -- "$SCRIPT_DIR/.." && pwd)
PKG=$(CDPATH= cd -- "$1" && pwd)
PREFIX=/opt/llm-tz
BIN_DIR=$PREFIX/bin
LIB_DIR=$PREFIX/lib
POLICY_SRC=$PKG/policy.json

POLICY_VALUES=$(python3 - "$POLICY_SRC" <<'PY'
import json
import os
import sys

path = os.path.abspath(sys.argv[1])
base = os.path.dirname(path)
with open(path, encoding="utf-8") as f:
    policy = json.load(f)

print(policy["policy_id"])
for key in ("model", "runtime_meta"):
    value = policy[key]
    print(value if os.path.isabs(value) else os.path.abspath(os.path.join(base, value)))
PY
)
mapfile -t POLICY_VALUES <<< "$POLICY_VALUES"
POLICY_ID=${POLICY_VALUES[0]}
MODEL_SRC=${POLICY_VALUES[1]}
META_SRC=${POLICY_VALUES[2]}
[[ "$POLICY_ID" =~ ^[A-Za-z0-9._-]+$ && "$POLICY_ID" != . && "$POLICY_ID" != .. ]]
MODEL_NAME=$(basename "$MODEL_SRC")
META_NAME=$(basename "$META_SRC")
POLICY_DIR=$PREFIX/policies/$POLICY_ID

getent group llmtz-runner >/dev/null || groupadd --system llmtz-runner
id -u llmtz-runner >/dev/null 2>&1 || \
  useradd --system --gid llmtz-runner --home-dir /nonexistent --shell /usr/sbin/nologin llmtz-runner
usermod -a -G video,render llmtz-runner

install -d -o root -g root -m 0755 /etc/llm-tz /usr/local/bin
install -d -o root -g llmtz-runner -m 0750 /etc/llm-tz/credentials
if [[ ! -f /etc/llm-tz/credentials/runner_auth.key ]]; then
  umask 027
  dd if=/dev/urandom of=/etc/llm-tz/credentials/runner_auth.key bs=32 count=1 status=none
fi
chown root:llmtz-runner /etc/llm-tz/credentials/runner_auth.key
chmod 0640 /etc/llm-tz/credentials/runner_auth.key

install -d -o root -g root -m 0755 "$BIN_DIR" "$LIB_DIR" "$PREFIX/policies" "$POLICY_DIR"
install -m 0755 "$REPO_ROOT/build-llmtz/bin/llama-cli" "$BIN_DIR/llama-cli"
install -m 0755 "$REPO_ROOT/llm-tz/host/llm_tz_host" "$BIN_DIR/llm_tz_host"
install -m 0755 "$SCRIPT_DIR/llm_tz_run.sh" "$BIN_DIR/llm_tz_run.sh"
ln -sfn "$BIN_DIR/llm_tz_run.sh" /usr/local/bin/llm-tz-run

cp -a "$REPO_ROOT"/build-llmtz/bin/lib*.so* "$LIB_DIR/"
cp -a "$REPO_ROOT/ggml/src/ggml-rknpu2/libs/librknnrt.so" "$LIB_DIR/"
cp -a "$REPO_ROOT/../sdk_bundle/teec_export_usr/lib"/libteec.so* "$LIB_DIR/"
chown -h root:root "$LIB_DIR"/*
chmod 0644 "$LIB_DIR"/*.so*

install -m 0644 "$MODEL_SRC" "$POLICY_DIR/$MODEL_NAME"
install -m 0644 "$META_SRC" "$POLICY_DIR/$META_NAME"
python3 - "$POLICY_SRC" "$POLICY_DIR/policy.json" "$MODEL_NAME" "$META_NAME" <<'PY'
import json
import sys

src, dst, model, meta = sys.argv[1:]
with open(src, encoding="utf-8") as f:
    policy = json.load(f)
policy["model"] = model
policy["runtime_meta"] = meta
for key in (
    "secret_dir", "secret_dir_usage", "runtime_requires_secret_dir",
    "secret_manifest", "secret_manifest_sha256",
    "act_group_perm_manifest", "act_group_perm_manifest_sha256",
    "orthmix_manifest", "orthmix_manifest_sha256",
):
    policy.pop(key, None)
with open(dst, "w", encoding="utf-8") as f:
    json.dump(policy, f, indent=2)
    f.write("\n")
PY
chown root:root "$POLICY_DIR"/*
chmod 0644 "$POLICY_DIR"/*

cat >/etc/llm-tz/runner.conf <<EOF
LLAMA_CLI=$BIN_DIR/llama-cli
TEEC_LIBRARY_PATH=$LIB_DIR
POLICY_DIR=$PREFIX/policies
EOF
chown root:root /etc/llm-tz/runner.conf
chmod 0644 /etc/llm-tz/runner.conf

env LD_LIBRARY_PATH="$LIB_DIR" "$BIN_DIR/llm_tz_host" provision-policy "$POLICY_SRC"
echo "deployed policy $POLICY_ID"
echo "run: sudo llm-tz-run --policy-id $POLICY_ID --mode protected -p Hello -n 16"
