"""Demo interactive passerelle hybride."""

import asyncio
import sys
from loguru import logger

from .hybrid_client import HybridLLMClient
from .models import RequeteHybride, TypeRoute


async def demo():
    client = HybridLLMClient()
    user_id = "demo_user"
    session_id = "demo_session"

    print("\n=== Passerelle Hybride OpenRouter + Ollama ===")
    print("Commandes : 'quit', 'stats', 'route <TYPE>', 'budget'")
    print("Types route : metier_rh, metier_it, routing, bavardage, creatif, inconnu\n")

    route_forcee: TypeRoute = None

    while True:
        try:
            user_input = input("👤 Vous : ").strip()
            if user_input.lower() in ("quit", "q", "exit"):
                break
            if user_input.lower() == "stats":
                stats = client.get_stats()
                print(f"📊 Requêtes: {stats.total_requetes} | Tokens: {stats.total_tokens}")
                print(f"   Par cible: {stats.par_cible}")
                print(f"   Par route: {stats.par_type_route}")
                print(f"   Budget jour: {stats.budget_jour.tokens_utilises}/{stats.budget_jour.pct_utilise(50000):.1f}%")
                continue
            if user_input.lower() == "budget":
                print(f"💰 Jour: {client.budget_jour.tokens_utilises} tokens | Mois: {client.budget_mois.tokens_utilises} tokens")
                continue
            if user_input.lower().startswith("route "):
                try:
                    route_forcee = TypeRoute(user_input.split(" ", 1)[1].lower())
                    print(f"🔀 Route forcée: {route_forcee}")
                except ValueError:
                    print(f"❌ Type invalide. Disponibles: {[r.value for r in TypeRoute]}")
                continue
            if not user_input:
                continue

            requete = RequeteHybride(
                texte=user_input,
                user_id=user_id,
                session_id=session_id,
                type_route=route_forcee,
            )
            route_forcee = None  # Reset après utilisation

            print("🤔 Réflexion...")
            reponse = await client.executer(requete)

            print(f"\n🤖 [{reponse.cible.value} | {reponse.modele_utilise} | {reponse.type_route.value}]")
            print(f"   {reponse.texte}")
            print(f"   ⏱️ {reponse.duree_ms}ms | 📥{reponse.tokens_entree} 📤{reponse.tokens_sortie} | {'🔄 FALLBACK' if reponse.fallback_utilise else '✅ OK'}\n")

        except KeyboardInterrupt:
            break
        except EOFError:
            break

    await client.close()
    print("\nAu revoir !")


if __name__ == "__main__":
    logger.remove()
    logger.add(sys.stderr, level="INFO")
    asyncio.run(demo())