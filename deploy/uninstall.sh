#!/usr/bin/env bash
set -euo pipefail

if [[ $EUID -ne 0 ]]; then
    echo "Run this with sudo: sudo deploy/uninstall.sh"
    exit 1
fi

APP_DIR=$(cd "$(dirname "$0")/.." && pwd)
APP_USER=${SUDO_USER:-pi}
APP_HOME=$(getent passwd "$APP_USER" | cut -d: -f6)

systemctl disable --now bioscan.service 2> /dev/null || true
rm -f /etc/systemd/system/bioscan.service
systemctl daemon-reload

AUTOSTART="$APP_HOME/.config/labwc/autostart"
if [[ -f $AUTOSTART ]]; then
    grep -vF "deploy/kiosk.sh" "$AUTOSTART" > "$AUTOSTART.tmp" || true
    mv "$AUTOSTART.tmp" "$AUTOSTART" && chown "$APP_USER:" "$AUTOSTART"
fi

if [[ "${1:-}" == "--purge" ]]; then
    rm -rf /etc/bioscan "$APP_DIR/data"
    echo "Removed the service, settings and data"
else
    echo "Removed the service. Settings (/etc/bioscan) and data ($APP_DIR/data) were kept."
fi
