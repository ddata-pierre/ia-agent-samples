import asyncio
import sys
from uuid import uuid4
from loguru import logger

from .graph import traiter_tour_it
from .database import TicketRepository


async def demo():
    user_id = "jean.dupont"
    session_id = f"it_sess_{uuid4().hex[:6]}"
    repo = TicketRepository()

    print("\n=== Agent Support IT (Qualification & Ticketing SQLite) ===")
    print("Commandes : 'quit', 'tickets' (voir la base SQLite), 'new' (nouveau ticket)\n")

    while True:
        try:
            user_input = input("👤 Vous : ").strip()
            if user_input.lower() in ("quit", "q", "exit"):
                break
            if user_input.lower() == "new":
                session_id = f"it_sess_{uuid4().hex[:6]}"
                print(f"🔄 Nouvelle session démarrée ({session_id})\n")
                continue
            if user_input.lower() == "tickets":
                tickets = await repo.lister_tickets_utilisateur(user_id)
                print(f"\n🗄️  Tickets enregistrés pour {user_id} ({len(tickets)}) :")
                for t in tickets:
                    print(f"  - [{t.ticket_id}] {t.categorie.value} | {t.urgence.value} | {t.resume} ({t.localisation})")
                print()
                continue
            if not user_input:
                continue

            print("🤔 Analyse en cours...")
            state = await traiter_tour_it(user_id, session_id, user_input)

            print(f"\n🤖 Agent IT :\n{state['reponse_agent']}\n")

            if not state["action_requise_utilisateur"]:
                print("ℹ️  Dossier clôturé. Saisissez un nouveau problème pour ouvrir un autre ticket.\n")

        except KeyboardInterrupt:
            break
        except EOFError:
            break

    print("\nAu revoir !")


if __name__ == "__main__":
    logger.remove()
    logger.add(sys.stderr, level="WARNING")
    asyncio.run(demo())