"""Tests for the OpenCanary config writer."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import json
import pytest

from app.config_writer import OpenCanaryConfigWriter


@pytest.fixture
def writer(tmp_path):
    config_path = str(tmp_path / "opencanary.conf")
    return OpenCanaryConfigWriter(config_path=config_path)


class TestDefaultConfig:
    def test_default_config_is_valid_json(self, writer):
        config = writer._default_config()
        assert isinstance(config, dict)
        assert "honeyiq" in config
        assert config["honeyiq"]["mode"] == "log"

    def test_default_config_has_required_services(self, writer):
        config = writer._default_config()
        assert "ssh.server" in config
        assert "http.server" in config


class TestApplyAction:
    def test_apply_log(self, writer):
        config = writer.apply_action("log")
        assert config["honeyiq"]["mode"] == "log"
        assert config["http.server"]["enabled"] is True
        assert config["ssh.server"]["enabled"] is True

    def test_apply_troll(self, writer):
        config = writer.apply_action("troll")
        assert config["honeyiq"]["mode"] == "troll"
        assert config["http.server"]["enabled"] is True
        assert config["ssh.server"]["enabled"] is True

    def test_apply_block_records_ip(self, writer):
        config = writer.apply_action("block", source_ip="1.2.3.4")
        assert config["honeyiq"]["mode"] == "block"
        assert "1.2.3.4" in config["honeyiq"]["blocked_ips"]

    def test_apply_block_no_duplicate_ips(self, writer):
        writer.apply_action("block", source_ip="1.2.3.4")
        config = writer.apply_action("block", source_ip="1.2.3.4")
        assert config["honeyiq"]["blocked_ips"].count("1.2.3.4") == 1

    def test_apply_block_multiple_ips(self, writer):
        writer.apply_action("block", source_ip="1.2.3.4")
        config = writer.apply_action("block", source_ip="5.6.7.8")
        assert "1.2.3.4" in config["honeyiq"]["blocked_ips"]
        assert "5.6.7.8" in config["honeyiq"]["blocked_ips"]

    def test_invalid_action_raises(self, writer):
        with pytest.raises(ValueError, match="Unknown action"):
            writer.apply_action("explode")

    def test_session_id_recorded(self, writer):
        config = writer.apply_action("log", session_id="sess-001")
        assert config["honeyiq"]["last_session_id"] == "sess-001"

    def test_action_recorded(self, writer):
        config = writer.apply_action("troll")
        assert config["honeyiq"]["last_action"] == "troll"


class TestReadWriteConfig:
    def test_write_and_read_roundtrip(self, writer):
        config = {"test_key": "test_value", "honeyiq": {"mode": "log", "blocked_ips": []}}
        writer.write_config(config)
        loaded = writer.read_config()
        assert loaded == config

    def test_backup_created_on_write(self, writer, tmp_path):
        # Write initial config
        config = writer._default_config()
        writer.write_config(config)
        # Write again — should create .bak
        writer.write_config(config)
        assert os.path.exists(writer.config_path + ".bak")
