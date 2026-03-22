"""
OpenCanary configuration writer.

Reads the existing opencanary.conf, applies an action decision
(block / troll / log), and writes the updated config back to disk.
"""
import json
import os
import subprocess
import shutil
from typing import Optional

DEFAULT_CONFIG_PATH = os.environ.get(
    "OPENCANARY_CONF", "/etc/opencanary.conf"
)
RELOAD_SCRIPT = os.path.join(
    os.path.dirname(__file__), "..", "scripts", "reload_opencanary.sh"
)


class OpenCanaryConfigWriter:
    """
    Manages read / modify / write of the OpenCanary JSON config file
    and triggers a daemon reload via a shell script.
    """

    def __init__(self, config_path: str = DEFAULT_CONFIG_PATH):
        self.config_path = config_path

    # ------------------------------------------------------------------
    # Low-level I/O
    # ------------------------------------------------------------------
    def read_config(self) -> dict:
        with open(self.config_path, "r") as f:
            return json.load(f)

    def write_config(self, config: dict):
        backup = self.config_path + ".bak"
        if os.path.exists(self.config_path):
            shutil.copy2(self.config_path, backup)
        with open(self.config_path, "w") as f:
            json.dump(config, f, indent=2)

    # ------------------------------------------------------------------
    # Action application
    # ------------------------------------------------------------------
    def apply_action(
        self,
        action: str,
        source_ip: Optional[str] = None,
        session_id: Optional[str] = None,
    ) -> dict:
        """
        Apply a defender action to the OpenCanary config.

        action: "block" | "troll" | "log"
        source_ip: IP to block (required for "block" action)
        session_id: optional correlation ID written to config comment

        Returns the updated config dict.
        """
        config = self._load_or_default()

        if action == "block":
            config = self._apply_block(config, source_ip)
        elif action == "troll":
            config = self._apply_troll(config)
        elif action == "log":
            config = self._apply_log(config)
        else:
            raise ValueError(f"Unknown action: {action!r}")

        # Record last decision in config metadata
        config.setdefault("honeyiq", {})
        config["honeyiq"]["last_action"] = action
        if source_ip:
            config["honeyiq"]["last_source_ip"] = source_ip
        if session_id:
            config["honeyiq"]["last_session_id"] = session_id

        self.write_config(config)
        return config

    def _apply_block(self, config: dict, source_ip: Optional[str]) -> dict:
        """
        Block mode: disable most services, add IP to blocklist.
        OpenCanary doesn't natively block, but we record it here;
        the reload script can push iptables rules derived from this list.
        """
        config.setdefault("honeyiq", {})
        blocked = config["honeyiq"].get("blocked_ips", [])
        if source_ip and source_ip not in blocked:
            blocked.append(source_ip)
        config["honeyiq"]["blocked_ips"] = blocked
        config["honeyiq"]["mode"] = "block"

        # Reduce honeycanary noise: disable high-interaction services
        for key in config:
            if key.startswith("portscan.") or key.startswith("ftp."):
                config[key]["enabled"] = False

        return config

    def _apply_troll(self, config: dict) -> dict:
        """
        Troll mode: enable tarpit / slow services, enable fake banners.
        This slows down the attacker and collects more intel.
        """
        config.setdefault("honeyiq", {})
        config["honeyiq"]["mode"] = "troll"

        # Enable HTTP and SSH with deceptive banners
        config.setdefault("http.server", {})
        config["http.server"]["enabled"] = True
        config["http.server"]["port"] = 80

        config.setdefault("ssh.server", {})
        config["ssh.server"]["enabled"] = True

        config.setdefault("telnet.server", {})
        config["telnet.server"]["enabled"] = True

        return config

    def _apply_log(self, config: dict) -> dict:
        """
        Log mode: ensure all services are running for passive observation.
        Minimal disruption to attacker; gather as much data as possible.
        """
        config.setdefault("honeyiq", {})
        config["honeyiq"]["mode"] = "log"

        # Enable all major honeypot services for maximum telemetry
        services = [
            "http.server", "ssh.server", "ftp.server",
            "telnet.server", "smb.server", "mysql.server",
        ]
        for svc in services:
            config.setdefault(svc, {})
            config[svc]["enabled"] = True

        return config

    def _load_or_default(self) -> dict:
        if os.path.exists(self.config_path):
            return self.read_config()
        return self._default_config()

    @staticmethod
    def _default_config() -> dict:
        """Minimal default OpenCanary config used when none exists."""
        return {
            "device.id": "honeyiq-1",
            "ip.ignorelist": [],
            "logtype": 1,
            "ssh.server": {"enabled": True, "port": 22, "version": "SSH-2.0-OpenSSH_5.1p1"},
            "http.server": {"enabled": True, "port": 80},
            "ftp.server": {"enabled": True, "port": 21},
            "telnet.server": {"enabled": True, "port": 23},
            "smb.server": {"enabled": False, "port": 445},
            "mysql.server": {"enabled": False, "port": 3306},
            "honeyiq": {"mode": "log", "blocked_ips": []},
        }

    # ------------------------------------------------------------------
    # Reload
    # ------------------------------------------------------------------
    def reload_daemon(self) -> subprocess.CompletedProcess:
        """Execute the reload shell script and return its result."""
        script = os.path.realpath(RELOAD_SCRIPT)
        result = subprocess.run(
            ["bash", script],
            capture_output=True,
            text=True,
            timeout=30,
        )
        return result
