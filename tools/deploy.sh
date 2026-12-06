#!/usr/bin/env bash
# Push the current code straight to the server (no GitHub, no console).
# Needs the server's DEPLOY_TOKEN (in /opt/ai-atc-phone/.env) in $DEPLOY_TOKEN or in .deploy-token (gitignored).
# Check nobody is on a call first: the install restarts the line.
set -euo pipefail
cd "$(dirname "$0")/.."
URL=${ATC_URL:-https://atc.smspilot.app}
TOKEN=${DEPLOY_TOKEN:-$(cat .deploy-token 2>/dev/null || true)}
[ -n "$TOKEN" ] || { echo "no DEPLOY_TOKEN (set it, or put it in .deploy-token)"; exit 1; }
VERSION="$(git rev-parse --short HEAD 2>/dev/null || echo local)$(git diff --quiet HEAD 2>/dev/null || echo -modified)-$(date +%m%d%H%M%S)"
TMP=$(mktemp -d); trap 'rm -rf "$TMP"' EXIT
echo "$VERSION" > "$TMP/VERSION"
git ls-files -co --exclude-standard | grep -v -e '^\.deploy-token$' -e '^\.env$' -e '^VERSION$' \
  | tar -czf "$TMP/bundle.tgz" -T - -C "$TMP" VERSION
echo "uploading $VERSION ($(du -h "$TMP/bundle.tgz" | cut -f1))"
curl -fsS -X POST --data-binary @"$TMP/bundle.tgz" -H "Authorization: Bearer $TOKEN" \
  -H "Content-Type: application/gzip" "$URL/deploy"; echo
for i in $(seq 45); do  # startup takes ~25 s (airport data, voices)
  sleep 2
  if curl -fsS "$URL/health" 2>/dev/null | grep -q "\"$VERSION\""; then echo "live: $VERSION"; exit 0; fi
done
echo "not live after 90s; deploy log:"; curl -fsS -H "Authorization: Bearer $TOKEN" "$URL/deploy/log" | tail -30; exit 1
