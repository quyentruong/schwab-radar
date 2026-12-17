#!/usr/bin/env bash
set -euo pipefail

# Idempotent production installer for schwab-radar:
# 1. Creates/updates .venv and installs requirements.txt
# 2. Validates .env and runs signal_scanner.py --preflight
# 3. Installs and starts systemd service (user-level by default, or --system)

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

SERVICE_NAME="schwab-radar"
MODE="user"
TIMEFRAME="1h"
PROVIDER=""
ENABLE_PAPER_TRADE="false"
ORDER_NOTIONAL="2000"
CRASH_POLICY="profitable"
SKIP_PREFLIGHT="false"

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
  --crash-policy POLICY   Crash State 2 policy: profitable | all | none [default: profitable]
  --skip-preflight        Skip preflight API check before enabling service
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
    --crash-policy) CRASH_POLICY="${2:?Missing value for --crash-policy}"; shift 2 ;;
    --skip-preflight) SKIP_PREFLIGHT="true"; shift ;;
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
  "${PYTHON_BIN}" -m venv "${VENV_DIR}"
fi
"${VENV_DIR}/bin/python" -m pip install --upgrade pip --quiet
"${VENV_DIR}/bin/pip" install -r "${PROJECT_DIR}/requirements.txt" --quiet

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
  SCANNER_ARGS+=("--enable-paper-trade" "--order-notional" "${ORDER_NOTIONAL}" "--crash-exit-policy" "${CRASH_POLICY}")
fi

if [[ "${SKIP_PREFLIGHT}" != "true" ]]; then
  echo "==> [4/5] Running preflight checks..."
  PREFLIGHT_CMD=("${VENV_DIR}/bin/python" "${PROJECT_DIR}/signal_scanner.py" "--preflight" "--timeframe" "${TIMEFRAME}")
  if [[ -n "${PROVIDER}" ]]; then
    PREFLIGHT_CMD+=("--provider" "${PROVIDER}")
  fi
  if [[ "${ENABLE_PAPER_TRADE}" == "true" ]]; then
    PREFLIGHT_CMD+=("--enable-paper-trade")
  fi
  (cd "${PROJECT_DIR}" && "${PREFLIGHT_CMD[@]}")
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

EXEC_PARTS=(
  "$(systemd_quote "${VENV_DIR}/bin/python")"
  "$(systemd_quote "${PROJECT_DIR}/signal_scanner.py")"
)
for arg in "${SCANNER_ARGS[@]}"; do
  EXEC_PARTS+=("$(systemd_quote "${arg}")")
done
EXEC_CMD="${EXEC_PARTS[*]}"

UNIT_CONTENT="[Unit]
Description=Schwab Radar Market Scanner & Alpaca Paper Trader
After=network-online.target
Wants=network-online.target

[Service]
Type=simple
WorkingDirectory=${PROJECT_DIR}
EnvironmentFile=${ENV_FILE}
Environment=PYTHONUNBUFFERED=1
ExecStart=${EXEC_CMD}
Restart=on-failure
RestartSec=30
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
  TARGET_USER="${SUDO_USER:-$(whoami)}"
  UNIT_PATH="/etc/systemd/system/${SERVICE_NAME}.service"
  SYSTEM_UNIT_CONTENT="${UNIT_CONTENT/WantedBy=default.target/WantedBy=multi-user.target}"
  SYSTEM_UNIT_CONTENT="${SYSTEM_UNIT_CONTENT/\[Service\]/[Service]
User=${TARGET_USER}}"
  printf "%s" "${SYSTEM_UNIT_CONTENT}" > "${UNIT_PATH}"
  systemctl daemon-reload
  systemctl enable "${SERVICE_NAME}.service"
  systemctl restart "${SERVICE_NAME}.service"
  echo "Installed & restarted: ${UNIT_PATH}"
  echo "Check status: sudo systemctl status ${SERVICE_NAME}"
  echo "Tail logs:    sudo journalctl -u ${SERVICE_NAME} -f"
else
  UNIT_DIR="${HOME}/.config/systemd/user"
  mkdir -p "${UNIT_DIR}"
  UNIT_PATH="${UNIT_DIR}/${SERVICE_NAME}.service"
  printf "%s" "${UNIT_CONTENT}" > "${UNIT_PATH}"
  systemctl --user daemon-reload
  systemctl --user enable "${SERVICE_NAME}.service"
  systemctl --user restart "${SERVICE_NAME}.service"
  if command -v loginctl >/dev/null 2>&1; then
    loginctl enable-linger "$(whoami)" >/dev/null 2>&1 || true
  fi
  echo "Installed & restarted: ${UNIT_PATH}"
  echo "Check status: systemctl --user status ${SERVICE_NAME}"
  echo "Tail logs:    journalctl --user -u ${SERVICE_NAME} -f"
fi
