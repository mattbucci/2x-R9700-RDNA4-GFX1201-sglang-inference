#!/usr/bin/env bash
# Start the GPU telemetry and PCIe link loggers at boot (systemd units), so a card fault after a reboot is
# never unobserved. Three units: per-card sensors (30 s), link error counters (pcie_link_errors.py watch) and
# link speed changes (pcie_link_errors.py speed --log). Logs go to OUT_DIR (default /data/logs/gpu-telemetry).
#
#   sudo scripts/install_link_loggers.sh          # write and enable the units; they start at the next boot
#   sudo scripts/install_link_loggers.sh --now    # also start them now (stop hand-started loggers first:
#                                                 # two error loggers clear each other's status bits)
#   sudo scripts/install_link_loggers.sh --remove
set -euo pipefail
[ "$(id -u)" = 0 ] || { echo "run as root"; exit 1; }
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OWNER="$(stat -c %U "$REPO")"
OUT="${OUT_DIR:-/data/logs/gpu-telemetry}"
UNITS=(r9700-gpu-telemetry r9700-link-watch r9700-link-speed)

if [ "${1:-}" = --remove ]; then
    systemctl disable --now "${UNITS[@]}" 2>/dev/null || true
    for u in "${UNITS[@]}"; do rm -f "/etc/systemd/system/$u.service"; done
    systemctl daemon-reload
    echo "removed: ${UNITS[*]}"
    exit 0
fi

unit() {  # name, description, user, command
    cat > "/etc/systemd/system/$1.service" <<EOF
[Unit]
Description=$2
After=multi-user.target

[Service]
User=$3
WorkingDirectory=$REPO
ExecStart=$4
Restart=always
RestartSec=10

[Install]
WantedBy=multi-user.target
EOF
}

mkdir -p "$OUT/pcie"
chown "$OWNER" "$OUT"
unit r9700-gpu-telemetry "GPU sensor log (scripts/gpu_telemetry.sh)" "$OWNER" \
    "/usr/bin/env OUT_DIR=$OUT /usr/bin/bash $REPO/scripts/gpu_telemetry.sh"
unit r9700-link-watch "PCIe link error log (scripts/pcie_link_errors.py watch)" root \
    "/usr/bin/python3 $REPO/scripts/pcie_link_errors.py watch --out $OUT/pcie/link-errors.jsonl --interval 2 --burst 0.1"
unit r9700-link-speed "PCIe link speed log (scripts/pcie_link_errors.py speed)" root \
    "/usr/bin/python3 $REPO/scripts/pcie_link_errors.py speed --log $OUT/pcie/link-speed.jsonl"
systemctl daemon-reload
systemctl enable "${UNITS[@]}"
if [ "${1:-}" = --now ]; then
    systemctl restart "${UNITS[@]}"
fi
systemctl --no-pager --lines=0 status "${UNITS[@]}" 2>/dev/null | grep -E '●|Loaded|Active' || true
