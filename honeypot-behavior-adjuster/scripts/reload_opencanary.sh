#!/usr/bin/env bash
# Reload OpenCanary daemon after config changes.
# Tries graceful restart first; falls back to full stop+start.
set -euo pipefail

log() { echo "[reload_opencanary] $*"; }

# Apply any iptables block rules derived from honeyiq blocked_ips list
apply_block_rules() {
    local conf="${OPENCANARY_CONF:-/etc/opencanary.conf}"
    if [ ! -f "$conf" ]; then return; fi

    python3 - "$conf" <<'PYEOF'
import json, subprocess, sys
conf_path = sys.argv[1]
with open(conf_path) as f:
    conf = json.load(f)
blocked = conf.get("honeyiq", {}).get("blocked_ips", [])
for ip in blocked:
    result = subprocess.run(
        ["iptables", "-C", "INPUT", "-s", ip, "-j", "DROP"],
        capture_output=True
    )
    if result.returncode != 0:
        subprocess.run(["iptables", "-A", "INPUT", "-s", ip, "-j", "DROP"], check=False)
        print(f"Blocked {ip}")
PYEOF
}

# ------------------------------------------------------------------
# Determine how OpenCanary is managed
# ------------------------------------------------------------------
if command -v systemctl &>/dev/null && systemctl is-enabled opencanary &>/dev/null 2>&1; then
    log "Reloading via systemd..."
    systemctl reload opencanary 2>/dev/null || systemctl restart opencanary
    log "systemd reload complete."

elif command -v opencanaryd &>/dev/null; then
    log "Reloading via opencanaryd..."
    opencanaryd --stop  2>/dev/null || true
    sleep 1
    opencanaryd --start
    log "opencanaryd restart complete."

else
    log "WARNING: Could not find opencanary service manager. Config written but daemon not reloaded."
    log "Start OpenCanary manually with: opencanaryd --start"
fi

# Apply IP block rules if iptables is available
if command -v iptables &>/dev/null; then
    apply_block_rules || log "WARNING: Could not apply iptables rules (may require root)"
fi

log "Done."
