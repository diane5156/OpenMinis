#!/usr/bin/env bash
set -euo pipefail

# Installs and starts agy-acp-bridge as a dedicated systemd service on Linux (127.0.0.1:18790).
# Safe alongside existing Caddy / Nginx / CLIProxyAPI services: binds strictly to loopback.

INSTALL_DIR="${INSTALL_DIR:-/opt/agy-acp-bridge}"
BRIDGE_PORT="${BRIDGE_PORT:-18790}"
BRIDGE_HOST="${BRIDGE_HOST:-127.0.0.1}"
AGY_BIN="${AGY_BIN:-$(command -v agy || echo /usr/local/bin/agy)}"
PUBLIC_BASE_URL="${PUBLIC_BASE_URL:-}"
SERVICE_USER="${SERVICE_USER:-root}"

if [[ -z "${BRIDGE_AUTH_TOKEN:-}" ]]; then
  BRIDGE_AUTH_TOKEN="agy_$(openssl rand -hex 24)"
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
mkdir -p "${INSTALL_DIR}" /var/lib/agy-acp-bridge/sessions
cp -f "${SCRIPT_DIR}/bridge.py" "${INSTALL_DIR}/bridge.py"
chmod 755 "${INSTALL_DIR}/bridge.py"

if [[ ! -x "${INSTALL_DIR}/.venv/bin/python" ]]; then
  python3 -m venv "${INSTALL_DIR}/.venv"
fi
"${INSTALL_DIR}/.venv/bin/pip" install --quiet --upgrade pip aiohttp

ENV_FILE="${INSTALL_DIR}/bridge.env"
cat > "${ENV_FILE}" <<EOF
BRIDGE_HOST=${BRIDGE_HOST}
BRIDGE_PORT=${BRIDGE_PORT}
AGY_BIN=${AGY_BIN}
BRIDGE_AUTH_TOKEN=${BRIDGE_AUTH_TOKEN}
PUBLIC_BASE_URL=${PUBLIC_BASE_URL}
BRIDGE_WORKSPACE_ROOT=/var/lib/agy-acp-bridge/sessions
BRIDGE_IDLE_TTL_SEC=1800
EOF
chmod 600 "${ENV_FILE}"

cat > /etc/systemd/system/agy-acp-bridge.service <<EOF
[Unit]
Description=OpenMinis Official Antigravity CLI (agy acp) Bridge
After=network-online.target
Wants=network-online.target

[Service]
Type=simple
User=${SERVICE_USER}
WorkingDirectory=${INSTALL_DIR}
EnvironmentFile=${ENV_FILE}
ExecStart=${INSTALL_DIR}/.venv/bin/python ${INSTALL_DIR}/bridge.py
Restart=on-failure
RestartSec=3
LimitNOFILE=65536

[Install]
WantedBy=multi-user.target
EOF

systemctl daemon-reload
systemctl enable --now agy-acp-bridge.service

echo "agy-acp-bridge is active on http://${BRIDGE_HOST}:${BRIDGE_PORT}"
echo "Env file: ${ENV_FILE}"
