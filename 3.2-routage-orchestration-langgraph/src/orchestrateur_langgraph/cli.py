"""Demo interactive orchestrateur multi-agents."""

import asyncio
import sys
from loguru import logger

from .graph import executer_orchestrateur, reprendre_apres_hitl
from .checkpoint import lister_sessions


async def demo():
    user_id = "demo_user"
    session_id = "demo_session_001"

    print("\n=== Orchestrateur Multi-Agents LangGraph ===")
    print("Commandes : 'quit', 'sessions', 'hitl <réponse>'\n")

    while True:
        try:
            user_input = input("👤 Vous : ").strip()
            if user_input.lower() in ("quit", "q", "exit"):
                break
            if user_input.lower() == "sessions":
                sessions = lister_sessions()
                for s in sessions:
                    print(f"  {s['thread_id']} | {s['timestamp']} | {s['metadata']}")
                continue
            if user_input.lower().startswith("hitl "):
                reponse = user_input[5:].strip()
                print(f"🔄 Reprise HITL avec: {reponse}")
                state = await reprendre_apres_hitl(session_id, reponse)
                print(f"🤖 {state['reponse_finale']}\n")
                continue
            if not user_input:
                continue

            print("🤔 Orchestration...")
            state = await executer_orchestrateur(user_id, session_id, user_input)

            print(f"\n🤖 Réponse :")
            print(f"   {state['reponse_finale']}")
            print(f"\n📊 Metadata : route={state.get('route_decision')} | "
                  f"conf={state.get('route_confidence',0):.2f} | "
                  f"noeuds={state['historique_noeuds']}")
            if state.get("hitl_pending"):
                print(f"⏸️  HUMAN-IN-THE-LOOP REQUIS : {state.get('hitl_question')}")
                print(f"   -> Répondez avec : hitl <votre réponse>")
            print()

        except KeyboardInterrupt:
            break
        except EOFError:
            break

    print("\nAu revoir !")


if __name__ == "__main__":
    logger.remove()
    logger.add(sys.stderr, level="INFO")
    asyncio.run(demo())