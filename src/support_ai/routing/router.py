"""Routage déterministe : mêmes entrées, même décision, et la règle appliquée est toujours enregistrée.

Aucun LLM n'intervient ici. Ordre d'évaluation :
  R0 sécurité des personnes      -> HUMAN  (aucune réponse générée)
  R1 une seule macro correspond  -> N1
  R2 diagnostic complexe         -> N3
  R3 demande documentaire + preuve forte dans le corpus -> N2
  R4 par défaut                  -> N3
"""

from __future__ import annotations

import re

from ..retrieval.hybrid import HybridSearch
from ..schemas import Level, Passage, RouteDecision, Ticket
from ..textutils import extract_codes, extract_fault_codes, fold
from .macros import MacroBook

# Motifs appliqués au texte sans accents. En cas de doute (« pas de blessé »), on préfère un humain.
_SAFETY = {
    "personne blessée ou accident": r"\b(?:bless\w+|accident\w*|electrocut\w+|electris\w+|choc electrique|injur\w+|verletz\w*|unfall)\b",
    "incendie, fumée ou explosion": r"\b(?:incendie|en feu|flammes?|fumee|explos\w+|brulure|on fire|smoke|feuer|rauch)\b",
    "fuite dangereuse": r"\b(?:fuite de gaz|gas leak|ammoniac|fuite (?:d')?acide|gasleck)\b",
    "dispositif de sécurité défaillant": r"\barret d'urgence\b.{0,60}\b(?:ne |plus|pas|inoperant|defaillant|hs\b)|"
    r"emergency stop\b.{0,60}\b(?:not|fail\w*|broken)",
    "neutralisation d'une sécurité": r"\b(?:shunt\w+|pont(?:er|e|age)|contourn\w+|neutralis\w+|desactiv\w+|bypass\w*|court-circuit\w+)\b"
    r".{0,60}\b(?:securite|carter|barriere|capteur de porte|arret d'urgence|safety|interlock|guard)\b",
}
_DIAGNOSTIC = {
    "panne intermittente": r"\b(?:intermittent\w*|aleatoire\w*|par moments?|parfois|de temps en temps|sometimes|random\w*|sporadisch)\b",
    "réparation déjà tentée": r"\b(?:malgre|deja (?:remplac|chang|essay|test|verifi|control)\w+|toujours (?:le meme|pareil|en panne)|"
    r"ne (?:marche|fonctionne) toujours pas|revient|already (?:replaced|tried|changed|checked)|still (?:not|fail\w*))\b",
    "cause inconnue": r"\b(?:sans raison|on ne comprend pas|je ne comprends pas|aucune idee|no idea|origine de la panne)\b",
}
_DOCUMENTARY = re.compile(
    r"\b(?:quel(?:le)?s?|comment|ou (?:trouver|se trouve)|que (?:signifie|veut dire)|signifi\w+|signification|procedure|notice|schema|"
    r"couple de serrage|parametr\w+|reglage|valeur|periodicite|frequence de|intervalle|reference d\w|caracteristiques?|"
    r"what|how (?:to|do|often|much)|which|where|meaning|procedure|torque|setting|specification|wiring|"
    r"wie|welche\w*|was bedeutet|bedeutung|anleitung)\b"
)


class Router:
    def __init__(self, macros: MacroBook, search: HybridSearch):
        self.macros = macros
        self.search = search

    def decide(self, ticket: Ticket) -> tuple[RouteDecision, list[Passage]]:
        folded = fold(ticket.text)

        if reasons := [label for label, pattern in _SAFETY.items() if re.search(pattern, folded, re.DOTALL)]:
            return RouteDecision(level=Level.HUMAN, rule="R0_securite", reasons=reasons), []

        fault_codes = extract_fault_codes(ticket.text)
        diagnostic = [label for label, pattern in _DIAGNOSTIC.items() if re.search(pattern, folded)]
        if len(fault_codes) > 1:
            diagnostic.append(f"plusieurs codes défaut : {', '.join(fault_codes)}")

        macros = self.macros.match(ticket)
        if len(macros) == 1 and not fault_codes and not diagnostic:
            macro = macros[0]
            return RouteDecision(level=Level.N1, rule="R1_macro", reasons=[macro.title], macro_id=macro.id), []

        if diagnostic:
            return RouteDecision(level=Level.N3, rule="R2_diagnostic", reasons=diagnostic), []

        if _DOCUMENTARY.search(folded) or extract_codes(ticket.text):
            result = self.search.search(ticket.text)
            if result.strong:
                return RouteDecision(level=Level.N2, rule="R3_documentaire", reasons=[result.reason]), result.passages
            return RouteDecision(level=Level.N3, rule="R4_defaut", reasons=[result.reason]), result.passages

        reason = "plusieurs macros possibles" if len(macros) > 1 else "aucune règle spécifique"
        return RouteDecision(level=Level.N3, rule="R4_defaut", reasons=[reason]), []
