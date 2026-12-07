"""Tests du script import_realm.py (sans Keycloak en cours d'exécution)."""

import json
from pathlib import Path

import pytest

REALM_FILE = Path(__file__).resolve().parent.parent / "realm" / "entreprise-realm.json"


def test_realm_file_exists():
    """Le fichier realm JSON existe."""
    assert REALM_FILE.exists()


def test_realm_json_loads():
    """Le JSON realm se charge sans erreur."""
    with open(REALM_FILE, "r", encoding="utf-8") as f:
        data = json.load(f)
    assert isinstance(data, dict)
    assert "realm" in data
    assert "clients" in data
    assert "users" in data


def test_realm_has_required_sections():
    """Le realm contient toutes les sections attendues."""
    with open(REALM_FILE, "r", encoding="utf-8") as f:
        data = json.load(f)
    for section in ("realm", "roles", "groups", "clients", "users"):
        assert section in data, f"Section manquante: {section}"
