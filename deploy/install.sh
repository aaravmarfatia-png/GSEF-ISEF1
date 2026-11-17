#!/usr/bin/env bash
# Installs BioScan so it starts by itself when the Pi powers on.
#   sudo deploy/install.sh              service + full-screen display
#   sudo deploy/install.sh --no-kiosk   service only
set -euo pipefail

if [[ $EUID -ne 0 ]]; then
    echo "Run this with sudo: sudo deploy/install.sh"
    exit 1
fi

APP_DIR=$(cd "$(dirname "$0")/.." && pwd)
APP_USER=${SUDO_USER:-pi}
APP_HOME=$(getent passwd "$APP_USER" | cut -d: -f6)
KIOSK=yes
[[ "${1:-}" == "--no-kiosk" ]] && KIOSK=no

echo "Installing BioScan from $APP_DIR for user $APP_USER"

apt-get update -qq
apt-get install -y -qq python3-venv v4l-utils curl

sudo -u "$APP_USER" python3 -m venv "$APP_DIR/.venv"
sudo -u "$APP_USER" "$APP_DIR/.venv/bin/pip" install -q -r "$APP_DIR/requirements.txt"

# Settings live outside the project so the email password never ends up in git.
install -d -m 755 /etc/bioscan
if [[ -f /etc/bioscan/bioscan.toml ]]; then
    echo "Keeping your existing /etc/bioscan/bioscan.toml"
else
    install -m 640 -o root -g "$APP_USER" "$APP_DIR/bioscan.toml" /etc/bioscan/bioscan.toml
    echo "Created /etc/bioscan/bioscan.toml (edit it to add your email settings)"
fi

usermod -aG video,dialout "$APP_USER"

sed -e "s|@USER@|$APP_USER|g" -e "s|@DIR@|$APP_DIR|g" "$APP_DIR/deploy/bioscan.service" \
    > /etc/systemd/system/bioscan.service
systemctl daemon-reload
systemctl enable bioscan.service
systemctl restart bioscan.service

if [[ $KIOSK == yes ]]; then
    if command -v raspi-config > /dev/null; then
        raspi-config nonint do_boot_behaviour B4   # log in to the desktop automatically
        raspi-config nonint do_blanking 1          # keep the screen on
    fi
    AUTOSTART="$APP_HOME/.config/labwc/autostart"
    LINE="\"$APP_DIR/deploy/kiosk.sh\" &"
    sudo -u "$APP_USER" mkdir -p "$(dirname "$AUTOSTART")"
    touch "$AUTOSTART" && chown "$APP_USER:" "$AUTOSTART"
    grep -qxF "$LINE" "$AUTOSTART" || echo "$LINE" >> "$AUTOSTART"
    chmod +x "$APP_DIR/deploy/kiosk.sh"
    echo "The display will open full screen after the next reboot"
fi

echo
echo "Done. Check it with: systemctl status bioscan"
echo "Edit settings with:  sudo nano /etc/bioscan/bioscan.toml  (then: sudo systemctl restart bioscan)"
