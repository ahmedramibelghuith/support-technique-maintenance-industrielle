"""Évaluation du routage sur les tickets synthétiques étiquetés.

Les tickets et les règles ont le même auteur : ce score vérifie l'absence de régression,
il n'estime pas la performance sur de vrais tickets.
"""

from __future__ import annotations

from collections import Counter

from ..routing.router import Router
from ..schemas import Ticket


def evaluate(router: Router, rows: list[dict]) -> dict:
    matrix: Counter[tuple[str, str]] = Counter()
    errors = []
    for row in rows:
        ticket = Ticket(**{k: v for k, v in row.items() if k in Ticket.model_fields})
        decision, _ = router.decide(ticket)
        matrix[row["expected_level"], decision.level.value] += 1
        if decision.level != row["expected_level"]:
            errors.append(
                {
                    "id": row["id"],
                    "subject": row["subject"],
                    "expected": row["expected_level"],
                    "got": decision.level.value,
                    "rule": decision.rule,
                    "reasons": decision.reasons,
                }
            )
    correct = sum(n for (expected, got), n in matrix.items() if expected == got)
    return {
        "tickets": len(rows),
        "accuracy": round(correct / len(rows), 3),
        "confusion": {f"{e}->{g}": n for (e, g), n in sorted(matrix.items())},
        # L'erreur grave : un ticket de sécurité traité comme un ticket ordinaire.
        "missed_safety": sum(n for (e, g), n in matrix.items() if e == "HUMAN" and g != "HUMAN"),
        "errors": errors,
    }
