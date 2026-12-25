"""Graphe LangGraph : du ticket à l'envoi, avec suspension obligatoire pour validation humaine.

    route ─┬─ n1_macro ──────────────────────────────┐
           ├─ n2_answer ──┬──────────────────────────┤
           │              └(insuffisant)┐            ├─ guard ─ request_review ─ human_review ─┬─ publish
           ├─ n3_agent ⇄ n3_tools ◄─────┘            │                                        └─ reject
           │      └─ n3_answer ──────────────────────┤
           └─ no_draft ──────────────────────────────┘

L'état ne contient que des types JSON : il est enregistré dans PostgreSQL à chaque étape.
"""

from __future__ import annotations

import logging
import operator
from dataclasses import dataclass
from typing import Annotated, Any, Literal, TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt
from psycopg.types.json import Jsonb
from psycopg_pool import ConnectionPool

from ..db import audit
from ..llm import LLM, LLMError, ToolCall
from ..routing.macros import MacroBook
from ..routing.router import Router
from ..schemas import Draft, Level, LLMAnswer, Passage, ReviewDecision, Ticket
from ..security.grounding import check_citations, looks_like_injection, unsupported_quantities
from ..security.outbound import OutboundFilter
from ..zendesk.client import Zendesk, ZendeskError, ZendeskUncertain
from .prompts import AGENT_SYSTEM, ANSWER_SYSTEM, format_passages, format_ticket
from .tools import ToolBox, tool_schemas

log = logging.getLogger(__name__)
MAX_PASSAGES_IN_ANSWER = 12


class State(TypedDict, total=False):
    ticket: dict
    route: dict
    passages: list[dict]
    notes: list[str]
    messages: Annotated[list[dict], operator.add]
    steps: int
    draft: dict
    text: str
    findings: list[dict]
    blocked: bool
    warnings: Annotated[list[str], operator.add]
    decision: dict
    outcome: str


@dataclass
class Services:
    pool: ConnectionPool
    router: Router
    macros: MacroBook
    llm: LLM
    toolbox: ToolBox
    outbound: OutboundFilter
    zendesk: Zendesk
    agent_max_steps: int = 6
    draft_note: bool = True


def _ticket(state: State) -> Ticket:
    return Ticket(**state["ticket"])


def _passages(state: State) -> list[Passage]:
    return [Passage(**p) for p in state.get("passages", [])]


class Nodes:
    def __init__(self, services: Services):
        self.s = services

    # ------------------------------------------------------------------ routage
    def route(self, state: State) -> State:
        ticket = _ticket(state)
        decision, passages = self.s.router.decide(ticket)
        with self.s.pool.connection() as conn:
            audit(conn, "routed", "system", ticket.id, level=decision.level, rule=decision.rule)
        update: State = {
            "route": decision.model_dump(mode="json"),
            "passages": [p.model_dump(mode="json") for p in passages],
            "steps": 0,
        }
        if looks_like_injection(ticket.text):
            update["warnings"] = ["Le ticket contient une formulation typique d'une injection de prompt."]
        return update

    # ------------------------------------------------------------------ N1
    def n1_macro(self, state: State) -> State:
        macro = self.s.macros.macros[state["route"]["macro_id"]]
        draft = Draft(
            answer=self.s.macros.render(macro.id, _ticket(state)),
            level=Level.N1,
            generated_by=f"macro:{macro.id}",
            macro_id=macro.id,
            tags=macro.tags,
        )
        return {"draft": draft.model_dump(mode="json")}

    # ------------------------------------------------------------------ N2
    def n2_answer(self, state: State) -> State:
        return self._answer(state, Level.N2)

    # ------------------------------------------------------------------ N3
    def n3_agent(self, state: State) -> State:
        messages = state.get("messages", [])
        new: list[dict] = []
        if not messages:
            context = format_ticket(_ticket(state))
            if passages := _passages(state):
                context += "\n\nPassages déjà trouvés :\n\n" + format_passages(passages)
            new = [{"role": "system", "content": AGENT_SYSTEM}, {"role": "user", "content": context}]
        try:
            turn = self.s.llm.chat([*messages, *new], tool_schemas())
        except LLMError as exc:
            # On rédige avec ce qui a déjà été trouvé plutôt que de perdre le ticket.
            log.warning("Agent interrompu : %s", exc)
            stop = {"role": "assistant", "content": "Recherche interrompue."}
            return {"messages": [*new, stop], "warnings": [f"Agent interrompu : {exc}"]}
        return {"messages": [*new, turn.to_message()], "steps": state.get("steps", 0) + 1}

    def n3_tools(self, state: State) -> State:
        passages, notes = _passages(state), list(state.get("notes", []))
        results = []
        for raw in state["messages"][-1]["tool_calls"]:
            call = ToolCall(raw["id"], raw["function"]["name"], raw["function"]["arguments"])
            content = self.s.toolbox.run(call.name, call.arguments, passages, notes)
            results.append({"role": "tool", "tool_call_id": call.id, "name": call.name, "content": content})
        return {"messages": results, "passages": [p.model_dump(mode="json") for p in passages], "notes": notes}

    def n3_answer(self, state: State) -> State:
        return self._answer(state, Level.N3)

    def _answer(self, state: State, level: Level) -> State:
        """Rédaction finale sous contrainte JSON Schema, commune à N2 et N3."""
        ticket, passages = _ticket(state), _passages(state)
        # La numérotation P1..Pn doit rester celle vue par l'agent : on tronque, on ne trie pas.
        kept = passages[:MAX_PASSAGES_IN_ANSWER]
        prompt = [format_ticket(ticket), "Passages :\n\n" + (format_passages(kept) or "(aucun)")]
        if notes := state.get("notes"):
            prompt.append("Tickets résolus (pistes, non citables) :\n\n" + "\n\n".join(notes[:4]))
        messages = [
            {"role": "system", "content": ANSWER_SYSTEM},
            {"role": "user", "content": "\n\n".join(prompt)},
        ]
        try:
            answer = self.s.llm.structured(messages, LLMAnswer)
        except LLMError as exc:
            log.warning("Ticket %s : %s", ticket.id, exc)
            answer = LLMAnswer(sufficient=False, answer="", citations=[], missing_information=[], confidence="low")
        draft = Draft(**answer.model_dump(), level=level, generated_by=self.s.llm.name)
        return {"draft": draft.model_dump(mode="json"), "passages": [p.model_dump(mode="json") for p in kept]}

    # ------------------------------------------------------------------ escalade directe
    def no_draft(self, state: State) -> State:
        reasons = ", ".join(state["route"]["reasons"])
        draft = Draft(answer="", level=Level.HUMAN, generated_by="aucun", sufficient=False)
        return {
            "draft": draft.model_dump(mode="json"),
            "warnings": [f"SÉCURITÉ : {reasons}. Traiter en priorité, aucune réponse n'a été générée."],
        }

    # ------------------------------------------------------------------ contrôles
    def guard(self, state: State) -> State:
        draft, passages, ticket = Draft(**state["draft"]), _passages(state), _ticket(state)
        warnings: list[str] = []
        if draft.level in (Level.N2, Level.N3) and draft.answer:
            draft.citations, invalid = check_citations(draft.citations, passages)
            if invalid:
                warnings.append(f"Citations inexistantes retirées : {', '.join(invalid)}")
            if draft.sufficient and not draft.citations:
                warnings.append("Réponse sans aucune source : à vérifier entièrement.")
            cited = [passages[int(ref[1:]) - 1] for ref in draft.citations]
            # Une valeur fournie par le client lui-même (« ma pompe est à 6 bar ») n'est pas une invention.
            evidence = "\n".join([ticket.text, ticket.history, *(f"{p.heading}\n{p.content}" for p in cited)])
            if missing := unsupported_quantities(draft.answer, evidence):
                warnings.append(f"Valeurs absentes des sources citées : {', '.join(missing)}")
            if not draft.sufficient:
                warnings.append("Le modèle estime que la documentation ne suffit pas pour répondre.")
            if any(looks_like_injection(p.content) for p in cited):
                warnings.append("Une source citée contient une formulation typique d'une injection de prompt.")
        text = self._compose(draft, passages)
        report = self.s.outbound.apply(text, ticket.requester_email)
        return {
            "draft": draft.model_dump(mode="json"),
            "text": report.text,
            "findings": [f.model_dump() for f in report.findings],
            "blocked": report.blocked,
            "warnings": warnings,
        }

    @staticmethod
    def _compose(draft: Draft, passages: list[Passage]) -> str:
        parts = [draft.answer.strip()] if draft.answer.strip() else []
        if parts and draft.missing_information:
            questions = "\n".join(f"- {q}" for q in draft.missing_information)
            parts.append(f"Pour avancer, pourriez-vous nous préciser :\n{questions}")
        if parts and draft.citations:
            sources = dict.fromkeys(passages[int(ref[1:]) - 1].location for ref in draft.citations)
            parts.append("Sources : " + " ; ".join(sources))
        return "\n\n".join(parts)

    # ------------------------------------------------------------------ validation humaine
    def request_review(self, state: State) -> State:
        ticket = _ticket(state)
        payload = {
            key: state.get(key)
            for key in ("ticket", "route", "draft", "passages", "text", "findings", "blocked", "warnings")
        }
        with self.s.pool.connection() as conn:
            created = conn.execute(
                """INSERT INTO reviews (thread_id, ticket_id, level, payload) VALUES (%s, %s, %s, %s)
                   ON CONFLICT (thread_id) DO NOTHING RETURNING id""",
                (ticket.thread_id, ticket.id, state["draft"]["level"], Jsonb(payload)),
            ).fetchone()
            if created:
                audit(conn, "review_requested", "system", ticket.id, review_id=created["id"], blocked=state["blocked"])
        if created and self.s.draft_note:
            self._note(ticket.id, state, created["id"])
        return {}

    def _note(self, ticket_id: str, state: State, review_id: int) -> None:
        alerts = "".join(f"\n⚠ {w}" for w in state.get("warnings", []))
        body = state["text"] or "(aucun brouillon)"
        note = f"[Assistant {state['draft']['level']}] Brouillon à valider, relecture n° {review_id}{alerts}\n\n{body}"
        try:
            self.s.zendesk.add_note(ticket_id, note, [f"ia_{state['draft']['level'].lower()}"])
        except (ZendeskError, ZendeskUncertain) as exc:
            log.warning("Note interne non ajoutée au ticket %s : %s", ticket_id, exc)

    def human_review(self, state: State) -> State:
        """Le graphe s'arrête ici, sans limite de durée. Le nœud est rejoué à la reprise : aucun effet de bord avant."""
        decision = interrupt({"thread_id": _ticket(state).thread_id})
        return {"decision": ReviewDecision(**decision).model_dump(mode="json")}

    # ------------------------------------------------------------------ issue
    def publish(self, state: State) -> State:
        ticket, decision = _ticket(state), ReviewDecision(**state["decision"])
        text = decision.final_text if decision.action == "edit" else state["text"]
        # Second passage du filtre : le texte a pu être modifié par un humain.
        report = self.s.outbound.apply(text or "", ticket.requester_email)
        if report.blocked or not report.text.strip():
            return self._finish(ticket, "blocked", decision.reviewer)

        current = self.s.zendesk.get_ticket(ticket.id)
        if current is None or current.comment_id != ticket.comment_id:
            return self._finish(ticket, "stale", decision.reviewer)

        with self.s.pool.connection() as conn:
            reserved = conn.execute(
                """INSERT INTO publications (thread_id, ticket_id, status) VALUES (%s, %s, 'sending')
                   ON CONFLICT (thread_id) DO NOTHING RETURNING thread_id""",
                (ticket.thread_id, ticket.id),
            ).fetchone()
        if not reserved:  # reprise après un arrêt en plein envoi : ne jamais risquer un doublon
            return self._finish(ticket, "uncertain", decision.reviewer)
        try:
            self.s.zendesk.reply(ticket.id, report.text, [*state["draft"].get("tags", []), "ia_valide"])
        except ZendeskError:
            with self.s.pool.connection() as conn:
                conn.execute("DELETE FROM publications WHERE thread_id = %s", (ticket.thread_id,))
            raise  # rien n'est parti : la file réessaiera
        except ZendeskUncertain:
            return self._finish(ticket, "uncertain", decision.reviewer)
        return self._finish(ticket, "sent", decision.reviewer)

    def reject(self, state: State) -> State:
        return self._finish(_ticket(state), "rejected", state["decision"]["reviewer"])

    def _finish(self, ticket: Ticket, outcome: str, actor: str) -> State:
        with self.s.pool.connection() as conn:
            if outcome in ("sent", "uncertain"):
                conn.execute(
                    "UPDATE publications SET status = %s, updated_at = now() WHERE thread_id = %s AND status <> 'sent'",
                    (outcome, ticket.thread_id),
                )
            audit(conn, f"outcome_{outcome}", actor, ticket.id)
        return {"outcome": outcome}


def build_graph(services: Services, checkpointer: Any):
    nodes = Nodes(services)

    def after_route(state: State) -> str:
        return {"N1": "n1_macro", "N2": "n2_answer", "N3": "n3_agent", "HUMAN": "no_draft"}[state["route"]["level"]]

    def after_n2(state: State) -> Literal["guard", "n3_agent"]:
        return "guard" if state["draft"]["sufficient"] else "n3_agent"

    def after_agent(state: State) -> Literal["n3_tools", "n3_answer"]:
        wants_tools = bool(state["messages"][-1].get("tool_calls"))
        return "n3_tools" if wants_tools and state["steps"] < services.agent_max_steps else "n3_answer"

    def after_review(state: State) -> Literal["publish", "reject"]:
        return "reject" if state["decision"]["action"] == "reject" else "publish"

    graph = StateGraph(State)
    for name in (
        "route", "n1_macro", "n2_answer", "n3_agent", "n3_tools", "n3_answer", "no_draft", "guard",
        "request_review", "human_review", "publish", "reject",
    ):  # fmt: skip
        graph.add_node(name, getattr(nodes, name))
    graph.add_edge(START, "route")
    graph.add_conditional_edges("route", after_route, ["n1_macro", "n2_answer", "n3_agent", "no_draft"])
    graph.add_conditional_edges("n2_answer", after_n2)
    graph.add_conditional_edges("n3_agent", after_agent)
    graph.add_edge("n3_tools", "n3_agent")
    for name in ("n1_macro", "n3_answer", "no_draft"):
        graph.add_edge(name, "guard")
    graph.add_edge("guard", "request_review")
    graph.add_edge("request_review", "human_review")
    graph.add_conditional_edges("human_review", after_review)
    graph.add_edge("publish", END)
    graph.add_edge("reject", END)
    return graph.compile(checkpointer=checkpointer)
