"""Tests du fichier realm JSON (structure, rôles, clients, utilisateurs)."""

import json
from pathlib import Path

import pytest

REALM_FILE = Path(__file__).resolve().parent.parent / "realm" / "entreprise-realm.json"


@pytest.fixture
def realm_data():
    with open(REALM_FILE, "r", encoding="utf-8") as f:
        return json.load(f)


def test_realm_json_is_valid(realm_data):
    """Le JSON realm se parse correctement."""
    assert realm_data["realm"] == "entreprise"
    assert realm_data["enabled"] is True


def test_realm_roles(realm_data):
    """Les 4 rôles entreprise sont définis."""
    realm_roles = realm_data["roles"]["realm"]
    role_names = {r["name"] for r in realm_roles}
    assert {"EMPLOYEE", "RH_MEMBER", "IT_SUPPORT", "MANAGER"}.issubset(role_names)


def test_realm_groups(realm_data):
    """Les groupes sont définis."""
    group_paths = {g["path"] for g in realm_data["groups"]}
    assert {"/RH", "/IT", "/Direction", "/Marketing", "/Finance"}.issubset(group_paths)


def test_realm_clients(realm_data):
    """Les 3 clients OIDC sont définis."""
    client_ids = {c["clientId"] for c in realm_data["clients"]}
    assert {"agent-orchestrateur", "streamlit-ui", "api-gateway"}.issubset(client_ids)


def test_agent_orchestrateur_client(realm_data):
    """Client agent-orchestrateur a les bons attributs."""
    clients = {c["clientId"]: c for c in realm_data["clients"]}
    client = clients["agent-orchestrateur"]
    assert client["publicClient"] is False
    assert client["serviceAccountsEnabled"] is True
    assert client["directAccessGrantsEnabled"] is True
    assert client["clientAuthenticatorType"] == "client-secret"
    assert "orchestrateur-secret-change-in-prod" in client["secret"]


def test_streamlit_ui_client(realm_data):
    """Client streamlit-ui est public PKCE."""
    clients = {c["clientId"]: c for c in realm_data["clients"]}
    client = clients["streamlit-ui"]
    assert client["publicClient"] is True
    assert client["standardFlowEnabled"] is True


def test_api_gateway_client(realm_data):
    """Client api-gateway est client credentials."""
    clients = {c["clientId"]: c for c in realm_data["clients"]}
    client = clients["api-gateway"]
    assert client["publicClient"] is False
    assert client["serviceAccountsEnabled"] is True


def test_realm_users(realm_data):
    """Les 4 utilisateurs test sont définis."""
    usernames = {u["username"] for u in realm_data["users"]}
    assert {"alice", "bob", "charlie", "diana"}.issubset(usernames)


def test_alice_attributes(realm_data):
    """Alice a les bons rôles et attributs."""
    users = {u["username"]: u for u in realm_data["users"]}
    alice = users["alice"]
    assert "RH_MEMBER" in alice["realmRoles"]
    assert alice["groups"] == ["/RH"]
    assert alice["attributes"]["service"] == ["Ressources Humaines"]
    assert alice["attributes"]["batiment"] == ["Bâtiment A"]
    assert alice["attributes"]["manager_id"] == ["diana"]


def test_bob_attributes(realm_data):
    """Bob a les bons rôles et attributs."""
    users = {u["username"]: u for u in realm_data["users"]}
    bob = users["bob"]
    assert "IT_SUPPORT" in bob["realmRoles"]
    assert bob["groups"] == ["/IT"]


def test_diana_attributes(realm_data):
    """Diana est manager."""
    users = {u["username"]: u for u in realm_data["users"]}
    diana = users["diana"]
    assert "MANAGER" in diana["realmRoles"]
    assert diana["groups"] == ["/Direction"]


def test_protocol_mappers(realm_data):
    """Les protocol mappers incluent roles, groups, username, email, service, batiment, manager_id."""
    clients = {c["clientId"]: c for c in realm_data["clients"]}
    mappers = clients["agent-orchestrateur"]["protocolMappers"]
    mapper_names = {m["name"] for m in mappers}
    assert {
        "roles mapper",
        "groups mapper",
        "username mapper",
        "email mapper",
        "service mapper",
        "batiment mapper",
        "manager mapper",
    }.issubset(mapper_names)
