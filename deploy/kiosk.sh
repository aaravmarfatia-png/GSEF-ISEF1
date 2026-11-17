#!/usr/bin/env bash
# Opens the display full screen once the scanner's page is up, and reopens it
# if the browser ever closes. Started from the desktop's autostart file.
URL=${BIOSCAN_URL:-http://127.0.0.1:5050}
BROWSER=$(command -v chromium || command -v chromium-browser)

for _ in $(seq 1 120); do
    curl -s -o /dev/null "$URL/stats" && break
    sleep 1
done

while true; do
    "$BROWSER" --kiosk --noerrdialogs --disable-infobars --no-first-run \
        --password-store=basic --incognito "$URL"
    sleep 2
done
