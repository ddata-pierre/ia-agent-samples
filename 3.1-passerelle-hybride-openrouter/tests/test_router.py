"""Tests routeur intention."""

import pytest
from hybrid_llm_gateway.router import RouteurIntent
from hybrid_llm_gateway.models import TypeRoute


def test_heuristique_metier_rh():
    router = RouteurIntent()
    route, conf = router.classifier_heuristique("Combien de jours de congés me reste-t-il ?")
    assert route == TypeRoute.METIER_RH
    assert conf > 0.05


def test_heuristique_metier_it():
    router = RouteurIntent()
    route, conf = router.classifier_heuristique("Mon imprimante ne marche plus, j'ai un message d'erreur")
    assert route == TypeRoute.METIER_IT
    assert conf > 0.05


def test_heuristique_routing():
    router = RouteurIntent()
    route, conf = router.classifier_heuristique("Quel agent peut m'aider pour me rediriger ?")
    assert route == TypeRoute.ROUTING


def test_heuristique_bavardage():
    router = RouteurIntent()
    route, conf = router.classifier_heuristique("Bonjour, comment ça va ?")
    assert route == TypeRoute.BAVARDAGE


def test_heuristique_creatif():
    router = RouteurIntent()
    route, conf = router.classifier_heuristique("Résume ce rapport en 3 points")
    assert route == TypeRoute.CREATIF


def test_heuristique_inconnu():
    router = RouteurIntent()
    route, conf = router.classifier_heuristique("Xyzabc123 inconnu")
    assert route == TypeRoute.INCONNU
    assert conf == 0.0