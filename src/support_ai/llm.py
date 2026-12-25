"""Client LLM : vLLM (API compatible OpenAI), ou un substitut déterministe sans modèle."""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass, field
from typing import Any, Protocol, TypeVar

from pydantic import BaseModel, ValidationError

from .config import Settings
from .schemas import LLMAnswer
from .security.egress import assert_private_endpoint
from .textutils import fold

log = logging.getLogger(__name__)
T = TypeVar("T", bound=BaseModel)
Message = dict[str, Any]


class LLMError(RuntimeError):
    """Sortie inexploitable (tronquée, hors schéma). Le ticket part alors à un humain."""


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: str  # JSON brut, validé ensuite par le modèle Pydantic de l'outil


@dataclass
class Turn:
    content: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)

    def to_message(self) -> Message:
        message: Message = {"role": "assistant", "content": self.content}
        if self.tool_calls:
            message["tool_calls"] = [
                {"id": c.id, "type": "function", "function": {"name": c.name, "arguments": c.arguments}}
                for c in self.tool_calls
            ]
        return message


class LLM(Protocol):
    name: str

    def chat(self, messages: list[Message], tools: list[dict]) -> Turn: ...

    def structured(self, messages: list[Message], schema: type[T]) -> T: ...


class VLLMClient:
    def __init__(self, settings: Settings):
        from openai import OpenAI

        assert_private_endpoint(settings.llm_base_url)
        self.name = settings.llm_model
        self._max_tokens = settings.llm_max_tokens
        self._client = OpenAI(
            base_url=settings.llm_base_url,
            api_key=settings.llm_api_key.get_secret_value(),
            timeout=settings.llm_timeout_s,
            max_retries=2,
        )

    def _create(self, messages: list[Message], **kwargs: Any):
        response = self._client.chat.completions.create(
            model=self.name, messages=messages, temperature=0.05, max_tokens=self._max_tokens, **kwargs
        )
        choice = response.choices[0]
        if choice.finish_reason == "length":
            raise LLMError("Réponse tronquée : augmenter LLM_MAX_TOKENS")
        return choice.message

    def chat(self, messages: list[Message], tools: list[dict]) -> Turn:
        message = self._create(messages, tools=tools, tool_choice="auto")
        calls = [ToolCall(c.id, c.function.name, c.function.arguments) for c in message.tool_calls or []]
        return Turn(message.content or "", calls)

    def structured(self, messages: list[Message], schema: type[T]) -> T:
        """Décodage contraint par JSON Schema, puis validation Pydantic.

        vLLM garantit la forme, mais toutes les contraintes (maxLength…) ne sont pas forcément
        appliquées par la grammaire : on valide toujours, avec une seule relance.
        """
        response_format = {
            "type": "json_schema",
            "json_schema": {"name": schema.__name__, "schema": schema.model_json_schema(), "strict": True},
        }
        for attempt in range(2):
            content = self._create(messages, response_format=response_format).content or ""
            try:
                return schema.model_validate_json(content)
            except ValidationError as exc:
                log.warning("Sortie structurée invalide (essai %d) : %s", attempt + 1, exc.error_count())
                messages = [
                    *messages,
                    {"role": "assistant", "content": content},
                    {"role": "user", "content": f"JSON invalide : {exc.errors(include_input=False)}. Corrige-le."},
                ]
        raise LLMError(f"Sortie non conforme au schéma {schema.__name__}")


class StubLLM:
    """Substitut extractif sans modèle : recopie les phrases des passages les plus proches de la question.

    Utile pour tester la chaîne (routage, outils, relecture, publication). Ce n'est pas une IA :
    les brouillons portent `generated_by = "stub-extractif"` et l'interface l'affiche.
    """

    name = "stub-extractif"
    _PASSAGE = re.compile(r'<passage ref="(P\d+)"[^>]*>\n(.*?)\n</passage>', re.DOTALL)

    def chat(self, messages: list[Message], tools: list[dict]) -> Turn:
        if any(m["role"] == "tool" for m in messages):
            return Turn("Recherche terminée.")
        query = self._question(messages)[:300]
        return Turn("", [ToolCall("stubcall1", "search_documentation", json.dumps({"query": query}))])

    def structured(self, messages: list[Message], schema: type[T]) -> T:
        if schema is not LLMAnswer:
            raise LLMError(f"Le stub ne sait pas produire {schema.__name__}")
        words = self._words(self._question(messages))
        context = "\n".join(str(m["content"]) for m in messages if m["role"] in ("user", "tool"))
        scored = []
        for ref, content in self._PASSAGE.findall(context):
            for sentence in re.split(r"(?<=[.!?])\s+|\n+", content):
                overlap = len(words & self._words(sentence))
                if overlap and 20 <= len(sentence) <= 400:
                    scored.append((overlap, ref, sentence.strip()))
        scored.sort(key=lambda s: -s[0])
        best = list(dict.fromkeys(scored))[:3]
        if not best or best[0][0] < 2:
            return LLMAnswer(
                sufficient=False,
                answer="Nous n'avons pas trouvé de réponse dans la documentation.",
                citations=[],
                missing_information=["Référence exacte de l'équipement", "Code défaut affiché"],
                confidence="low",
            )
        return LLMAnswer(
            sufficient=True,
            answer="Extraits de la documentation :\n" + "\n".join(f"- {s}" for _, _, s in best),
            citations=list(dict.fromkeys(ref for _, ref, _ in best)),
            missing_information=[],
            confidence="low",
        )

    @staticmethod
    def _question(messages: list[Message]) -> str:
        for message in messages:
            if found := re.search(r"<ticket>\n(.*?)\n</ticket>", str(message["content"]), re.DOTALL):
                return found.group(1)
        return ""

    @staticmethod
    def _words(text: str) -> set[str]:
        return {w[:7] for w in re.findall(r"[a-z0-9]{4,}", fold(text))}


def make_llm(settings: Settings) -> LLM:
    return VLLMClient(settings) if settings.llm_backend == "vllm" else StubLLM()
