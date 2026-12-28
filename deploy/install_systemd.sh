#!/usr/bin/env bash
set -euo pipefail

# Idempotent production installer for schwab-radar:
# 1. Creates/updates .venv and installs requirements.txt
# 2. Validates .env and runs main.py scan --preflight
# 3. Installs and starts systemd service (user-level by default, or --system)

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

SERVICE_NAME="schwab-radar"
MODE="user"
TIMEFRAME="1h"
PROVIDER=""
ENABLE_PAPER_TRADE="false"
ORDER_NOTIONAL="2000"
MAX_OPEN_POSITIONS="5"
CRASH_POLICY="profitable"
SKIP_PREFLIGHT="false"
SKIP_DISCORD_BOT="false"

usage() {
  cat <<EOF
Usage: $(basename "$0") [OPTIONS]

Options:
  --user                  Install as systemd user service (~/.config/systemd/user) [default]
  --system                Install as systemd system service (/etc/systemd/system, requires root/sudo)
  --timeframe TF          Candle timeframe: 1h or 15m [default: 1h]
  --provider NAME         Market data provider: alpaca or schwab [default: from .env]
  --enable-paper-trade    Enable Alpaca Paper auto-trading (paper-api.alpaca.markets only)
  --order-notional USD    Fixed dollar notional per BUY order [default: 2000]
  --max-open-positions N  Maximum concurrent Paper positions/orders [default: 5]
  --crash-policy POLICY   Crash State 2 policy: profitable | all | none [default: profitable]
  --skip-preflight        Skip preflight API check before enabling service
  --skip-discord-bot      Skip auto-installing schwab-radar-bot even if DISCORD_BOT_TOKEN is set
  -h, --help              Show this help
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --user) MODE="user"; shift ;;
    --system) MODE="system"; shift ;;
    --timeframe) TIMEFRAME="${2:?Missing value for --timeframe}"; shift 2 ;;
    --provider) PROVIDER="${2:?Missing value for --provider}"; shift 2 ;;
    --enable-paper-trade) ENABLE_PAPER_TRADE="true"; shift ;;
    --order-notional) ORDER_NOTIONAL="${2:?Missing value for --order-notional}"; shift 2 ;;
    --max-open-positions) MAX_OPEN_POSITIONS="${2:?Missing value for --max-open-positions}"; shift 2 ;;
    --crash-policy) CRASH_POLICY="${2:?Missing value for --crash-policy}"; shift 2 ;;
    --skip-preflight) SKIP_PREFLIGHT="true"; shift ;;
    --skip-discord-bot) SKIP_DISCORD_BOT="true"; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown option: $1" >&2; usage; exit 1 ;;
  esac
done

case "${TIMEFRAME}" in
  1h|15m) ;;
  *) echo "ERROR: Invalid --timeframe '${TIMEFRAME}' (expected 1h or 15m)." >&2; exit 1 ;;
esac

if [[ -n "${PROVIDER}" ]]; then
  case "${PROVIDER}" in
    alpaca|schwab) ;;
    *) echo "ERROR: Invalid --provider '${PROVIDER}' (expected alpaca or schwab)." >&2; exit 1 ;;
  esac
fi

case "${CRASH_POLICY}" in
  profitable|all|none) ;;
  *) echo "ERROR: Invalid --crash-policy '${CRASH_POLICY}' (expected profitable, all, or none)." >&2; exit 1 ;;
esac

if ! [[ "${ORDER_NOTIONAL}" =~ ^[0-9]+([.][0-9]+)?$ ]] || [[ "${ORDER_NOTIONAL}" == "0" ]]; then
  echo "ERROR: Invalid --order-notional '${ORDER_NOTIONAL}' (expected positive number)." >&2
  exit 1
fi

if ! [[ "${MAX_OPEN_POSITIONS}" =~ ^[1-9][0-9]*$ ]]; then
  echo "ERROR: Invalid --max-open-positions '${MAX_OPEN_POSITIONS}' (expected positive integer >= 1)." >&2
  exit 1
fi

echo "==> [1/5] Checking Python runtime..."
PYTHON_BIN=""
for candidate in python3.13 python3.12 python3.11 python3; do
  if command -v "${candidate}" >/dev/null 2>&1; then
    if "${candidate}" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 11) else 1)'; then
      PYTHON_BIN="$(command -v "${candidate}")"
      break
    fi
  fi
done

if [[ -z "${PYTHON_BIN}" ]]; then
  echo "ERROR: Python >= 3.11 is required." >&2
  exit 1
fi
echo "    Using Python: ${PYTHON_BIN} ($("${PYTHON_BIN}" --version))"

echo "==> [2/5] Setting up virtualenv & installing requirements..."
VENV_DIR="${PROJECT_DIR}/.venv"
if [[ ! -x "${VENV_DIR}/bin/python" ]]; then
  if command -v uv >/dev/null 2>&1; then
    uv venv "${VENV_DIR}" --python "${PYTHON_BIN}"
  else
    "${PYTHON_BIN}" -m venv "${VENV_DIR}"
  fi
fi
if "${VENV_DIR}/bin/python" -m pip --version >/dev/null 2>&1; then
  "${VENV_DIR}/bin/python" -m pip install --upgrade pip --quiet
  "${VENV_DIR}/bin/python" -m pip install -r "${PROJECT_DIR}/requirements.txt" --quiet
elif command -v uv >/dev/null 2>&1; then
  uv pip install --python "${VENV_DIR}/bin/python" -r "${PROJECT_DIR}/requirements.txt" --quiet
else
  echo "ERROR: Neither pip (in ${VENV_DIR}) nor uv is available to install requirements." >&2
  exit 1
fi

echo "==> [3/5] Checking .env configuration..."
ENV_FILE="${PROJECT_DIR}/.env"
if [[ ! -f "${ENV_FILE}" ]]; then
  cp "${PROJECT_DIR}/.env.example" "${ENV_FILE}"
  echo "Created ${ENV_FILE} from .env.example."
  echo "Please edit ${ENV_FILE} with your API keys & DISCORD_WEBHOOK_URL, then re-run this script."
  exit 1
fi

SCANNER_ARGS=("--non-interactive" "--timeframe" "${TIMEFRAME}")
if [[ -n "${PROVIDER}" ]]; then
  SCANNER_ARGS+=("--provider" "${PROVIDER}")
fi
if [[ "${ENABLE_PAPER_TRADE}" == "true" ]]; then
  SCANNER_ARGS+=("--enable-paper-trade" "--order-notional" "${ORDER_NOTIONAL}" "--max-open-positions" "${MAX_OPEN_POSITIONS}" "--crash-exit-policy" "${CRASH_POLICY}")
fi

BOT_SERVICE_NAME="${SERVICE_NAME}-bot"
INSTALL_DISCORD_BOT="false"
if [[ "${SKIP_DISCORD_BOT}" != "true" ]]; then
  BOT_TOKEN_PRESENT="$("${VENV_DIR}/bin/python" -c '
import sys
from dotenv import dotenv_values
val = (dotenv_values(sys.argv[1]).get("DISCORD_BOT_TOKEN") or "").strip()
placeholders = {"", "your_bot_token_here", "your_discord_bot_token_here"}
print("true" if val not in placeholders else "false")
' "${ENV_FILE}")"
  if [[ "${BOT_TOKEN_PRESENT}" == "true" ]]; then
    INSTALL_DISCORD_BOT="true"
    echo "    Detected DISCORD_BOT_TOKEN in .env -> will also install ${BOT_SERVICE_NAME}.service"
  else
    echo "    DISCORD_BOT_TOKEN not set -> skipping ${BOT_SERVICE_NAME}.service"
  fi
fi

if [[ "${SKIP_PREFLIGHT}" != "true" ]]; then
  echo "==> [4/5] Running preflight checks..."
  PREFLIGHT_CMD=("${VENV_DIR}/bin/python" "${PROJECT_DIR}/main.py" "scan" "--preflight" "--timeframe" "${TIMEFRAME}")
  if [[ -n "${PROVIDER}" ]]; then
    PREFLIGHT_CMD+=("--provider" "${PROVIDER}")
  fi
  if [[ "${ENABLE_PAPER_TRADE}" == "true" ]]; then
    PREFLIGHT_CMD+=("--enable-paper-trade")
  fi
  (cd "${PROJECT_DIR}" && "${PREFLIGHT_CMD[@]}")
  if [[ "${INSTALL_DISCORD_BOT}" == "true" ]]; then
    (cd "${PROJECT_DIR}" && "${VENV_DIR}/bin/python" "${PROJECT_DIR}/main.py" "bot" "--preflight" "--service-name" "${SERVICE_NAME}" "--systemd-mode" "${MODE}" "--timeframe" "${TIMEFRAME}")
  fi
else
  echo "==> [4/5] Skipping preflight check (--skip-preflight)."
fi

echo "==> [5/5] Installing systemd service (${MODE} mode)..."
systemd_quote() {
  local s="$1"
  s="${s//\\/\\\\}"
  s="${s//\"/\\\"}"
  printf '"%s"' "${s}"
}

build_exec_cmd() {
  local parts=()
  for item in "$@"; do
    parts+=("$(systemd_quote "${item}")")
  done
  printf '%s' "${parts[*]}"
}

install_systemd_unit() {
  local unit_name="$1"
  local description="$2"
  local after_units="$3"
  local restart_sec="$4"
  local exec_cmd="$5"

  local unit_content="[Unit]
Description=${description}
After=${after_units}
Wants=network-online.target

[Service]
Type=simple
WorkingDirectory=${PROJECT_DIR}
EnvironmentFile=${ENV_FILE}
Environment=PYTHONUNBUFFERED=1
ExecStart=${exec_cmd}
Restart=on-failure
RestartSec=${restart_sec}
TimeoutStopSec=30
KillSignal=SIGTERM

[Install]
WantedBy=default.target
"

  if [[ "${MODE}" == "system" ]]; then
    if [[ "${EUID}" -ne 0 ]]; then
      echo "ERROR: --system requires root privileges (run with sudo)." >&2
      exit 1
    fi
    local target_user="${SUDO_USER:-$(whoami)}"
    local unit_path="/etc/systemd/system/${unit_name}.service"
    local sys_content="${unit_content/WantedBy=default.target/WantedBy=multi-user.target}"
    sys_content="${sys_content/\[Service\]/[Service]
User=${target_user}}"
    printf "%s" "${sys_content}" > "${unit_path}"
    systemctl daemon-reload
    systemctl enable "${unit_name}.service"
    systemctl restart "${unit_name}.service"
    echo "Installed & restarted: ${unit_path}"
  else
    local unit_dir="${HOME}/.config/systemd/user"
    mkdir -p "${unit_dir}"
    local unit_path="${unit_dir}/${unit_name}.service"
    printf "%s" "${unit_content}" > "${unit_path}"
    systemctl --user daemon-reload
    systemctl --user enable "${unit_name}.service"
    systemctl --user restart "${unit_name}.service"
    echo "Installed & restarted: ${unit_path}"
  fi
}

SCANNER_EXEC_CMD="$(build_exec_cmd "${VENV_DIR}/bin/python" "${PROJECT_DIR}/main.py" "scan" "${SCANNER_ARGS[@]}")"
install_systemd_unit \
  "${SERVICE_NAME}" \
  "Schwab Radar Market Scanner & Alpaca Paper Trader" \
  "network-online.target" \
  "30" \
  "${SCANNER_EXEC_CMD}"

INSTALLED_UNITS=("${SERVICE_NAME}")
if [[ "${INSTALL_DISCORD_BOT}" == "true" ]]; then
  BOT_EXEC_CMD="$(build_exec_cmd "${VENV_DIR}/bin/python" "${PROJECT_DIR}/main.py" "bot" "--service-name" "${SERVICE_NAME}" "--systemd-mode" "${MODE}" "--timeframe" "${TIMEFRAME}")"
  install_systemd_unit \
    "${BOT_SERVICE_NAME}" \
    "Schwab Radar Discord Gateway Bot" \
    "network-online.target ${SERVICE_NAME}.service" \
    "15" \
    "${BOT_EXEC_CMD}"
  INSTALLED_UNITS+=("${BOT_SERVICE_NAME}")
fi

if [[ "${MODE}" == "system" ]]; then
  echo "Check status: sudo systemctl status ${INSTALLED_UNITS[*]}"
  echo "Tail logs:    sudo journalctl -u ${SERVICE_NAME} -f"
  if [[ "${INSTALL_DISCORD_BOT}" == "true" ]]; then
    echo "Bot logs:     sudo journalctl -u ${BOT_SERVICE_NAME} -f"
  fi
else
  if command -v loginctl >/dev/null 2>&1; then
    loginctl enable-linger "$(whoami)" >/dev/null 2>&1 || true
  fi
  echo "Check status: systemctl --user status ${INSTALLED_UNITS[*]}"
  echo "Tail logs:    journalctl --user -u ${SERVICE_NAME} -f"
  if [[ "${INSTALL_DISCORD_BOT}" == "true" ]]; then
    echo "Bot logs:     journalctl --user -u ${BOT_SERVICE_NAME} -f"
  fi
fi
