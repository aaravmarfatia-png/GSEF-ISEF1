#!/usr/bin/env bash
# Saves the firmware on the Pico as main.py, so it runs on every power-up, then
# checks that it answers. The Pico needs MicroPython installed first (see README).
set -euo pipefail

APP_DIR=$(cd "$(dirname "$0")/.." && pwd)
MPREMOTE="$APP_DIR/.venv/bin/mpremote"
PY="$APP_DIR/.venv/bin/python"
cd "$APP_DIR"

# The scanner holds the serial port, so pause it while flashing.
WAS_RUNNING=no
if systemctl is-active --quiet bioscan 2> /dev/null; then
    WAS_RUNNING=yes
    sudo systemctl stop bioscan
fi

"$MPREMOTE" connect auto cp "$APP_DIR/pico/main.py" :main.py
echo "Files on the Pico:"
"$MPREMOTE" connect auto fs ls
"$MPREMOTE" connect auto reset
sleep 3

"$PY" - << 'PYEOF'
import sys
sys.path.insert(0, ".")  # the project folder (the script cd-s there)
from bioscan.stage import StageLink, find_pico_port

link = StageLink(find_pico_port("auto"))
link.ping()
print("Pico answers on", link.port, "- boot id", link.identify(), "- position", link.query_position())
link.close()
PYEOF

if [[ $WAS_RUNNING == yes ]]; then
    sudo systemctl start bioscan
fi
echo "Firmware installed as main.py; it will start on every power-up."
