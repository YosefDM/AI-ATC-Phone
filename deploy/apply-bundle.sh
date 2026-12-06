#!/usr/bin/env bash
# Installed as /usr/local/sbin/ai-atc-apply-bundle; run by ai-atc-deploy.service (root) when POST /deploy drops a
# bundle. Copies the app files in, updates packages and restarts the line. Systemd units are never touched here
# (only install.sh does that), so an uploaded bundle can't change how the server itself is set up.
set -euo pipefail
DEST=/opt/ai-atc-phone
IN="$DEST/data/incoming/bundle.tgz"
LOG=/var/log/ai-atc-deploy.log  # outside the app user's folders, so the app can't tamper with it
exec >>"$LOG" 2>&1
chmod 644 "$LOG"
[ -e "$IN" ] || exit 0
echo "=== $(date '+%F %T') deploy"
STAGE=$(mktemp -d)
trap 'rm -rf "$STAGE"' EXIT
if [ -L "$IN" ] || [ ! -f "$IN" ]; then rm -f "$IN"; echo "FAILED: not a regular file"; exit 1; fi
mv "$IN" "$STAGE/bundle.tgz"
mkdir "$STAGE/src"
tar -xzf "$STAGE/bundle.tgz" -C "$STAGE/src" --no-same-owner --no-same-permissions || { echo "FAILED: bad bundle"; exit 1; }
for f in atc/server.py requirements.txt deploy/ai-atc.service; do
  [ -f "$STAGE/src/$f" ] || { echo "FAILED: $f missing from the bundle"; exit 1; }
done
rsync -a --delete --exclude /.git --exclude /.venv --exclude /.env --exclude /data --exclude /voices --exclude /logs \
  --exclude __pycache__ "$STAGE/src/" "$DEST/"
chown -R aiatc:aiatc "$DEST"
chmod 600 "$DEST/.env"
# packages install as the app user, not root: a package's setup code never runs with root rights
runuser -u aiatc -- "$DEST/.venv/bin/pip" install -q --no-input -r "$DEST/requirements.txt"
systemctl restart ai-atc
for i in $(seq 30); do  # the line loads airports and voices at startup: give it up to a minute
  sleep 2
  if curl -fsS http://127.0.0.1:8090/health; then echo; echo "OK $(cat "$DEST/VERSION" 2>/dev/null)"; exit 0; fi
done
echo "FAILED: health check"
systemctl status ai-atc --no-pager -n 20 || true
exit 1
