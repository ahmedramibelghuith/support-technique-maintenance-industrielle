# Automatisation du support technique – Maintenance industrielle

**Français** | [English](README.en.md)

## À propos

Assistant qui prépare les réponses aux tickets Zendesk à partir de notices techniques stockées dans SharePoint. Le LLM est prévu pour tourner en local et **aucune réponse ne part sans validation humaine**.

Projet personnel (septembre – décembre 2026). Toute la chaîne fonctionne de bout en bout avec des substituts légers. Les vrais modèles et les vrais services sont branchés mais **n'ont pas encore été exécutés** : voir les [limites connues](#limites-connues).

## Architecture

![Schéma de l'architecture : SharePoint et Zendesk dans le cloud, traitement en local](docs/architecture.fr.svg)

1. Lecture des PDF modifiés dans SharePoint, par synchronisation delta.
2. Extraction, découpage, calcul des vecteurs et indexation.
3. Arrivée d'un ticket par webhook signé, puis mise en file d'attente.
4. Recherche hybride dans les notices, par le routeur puis par l'agent.
5. Rédaction du brouillon par le LLM, pour N2 et N3 seulement.
6. Relecture par un technicien.
7. Envoi de la réponse validée.

### Routage des tickets

![Schéma du routage : N1 réponse type, N2 recherche documentaire, N3 agent, ou expert humain](docs/routing.fr.svg)

## Technologies

| Domaine | Outils |
|---|---|
| Langage et API | Python 3.11+, FastAPI, Pydantic, Typer |
| Agent | LangGraph, avec état enregistré dans PostgreSQL |
| LLM | Ministral 3 8B servi par vLLM, sorties JSON Schema et appels d'outils typés |
| Documents | Docling (extraction), BGE-M3 (vecteurs) |
| Recherche | PostgreSQL 17, pgvector (HNSW), recherche plein texte, fusion RRF |
| Intégrations | Microsoft Graph (SharePoint), Entra ID, API Zendesk |
| Exécution et tests | Docker Compose, pytest, Ruff |

## Démarrer sans télécharger de modèle

```bash
python3 -m venv .venv && source .venv/bin/activate     # Python 3.11 ou plus
pip install -e ".[dev]"
cp -n .env.example .env
docker compose up -d --wait db

supportai init-db
python scripts/download_corpus.py --limit 24 --max-mb 8   # vrais manuels industriels
supportai ingest
supportai import-resolved
supportai demo                                         # traite les 35 tickets synthétiques
```

Relire et envoyer :

```bash
# dans .env : REVIEWER_TOKENS={"camille":"<openssl rand -hex 32>"}
supportai serve        # http://127.0.0.1:8787
supportai worker       # dans un autre terminal : envoie ce qui est validé
```

En mode `mock`, les « envois » s'écrivent dans `data/outbox.jsonl`. Autres commandes : `supportai --help`.

Dans ce mode, trois substituts remplacent les modèles : `pypdf` (Docling), `hashing` (BGE-M3) et `stub` (Ministral). Ils font tourner toute la chaîne mais **ne mesurent pas la qualité du système final** : le stub recopie des phrases, il ne raisonne pas.

## Données

| Usage | Source | Remarque |
|---|---|---|
| Corpus PDF | [Internet Archive](https://archive.org/details/manuals), via `scripts/download_corpus.py` | Automates, CNC, variateurs, pompes, compresseurs, soudage, robots. Surtout en anglais. La plupart restent sous droit d'auteur : usage personnel, ne pas redistribuer. |
| Évaluation de la recherche | [Industrial-Instruction](https://huggingface.co/datasets/Parssky/industrial-instruction-dataset) (Panasonic) | 1 000 questions avec leurs sources. CC BY-NC 4.0. Questions générées par LLM. |
| Tickets | `data/tickets_synthetiques.jsonl` | 35 tickets **synthétiques** étiquetés par niveau. Aucun jeu public de tickets de maintenance industrielle en français n'a été trouvé. |
| Tickets résolus | `data/tickets_resolus_synthetiques.jsonl` | 8 exemples **synthétiques**. |

Jeu écarté : [customer-support-tickets](https://huggingface.co/datasets/Tobi-Bueck/customer-support-tickets) (support informatique, anglais et allemand).

## Passer aux vrais modèles

Matériel : la [fiche de Ministral 3 8B](https://huggingface.co/mistralai/Ministral-3-8B-Instruct-2512) annonce 12 Go de VRAM en FP8. Prévoir 16 Go avec le contexte utilisé ici.

```bash
pip install -e ".[ml]"
export HF_HOME=$PWD/models
hf download mistralai/Ministral-3-8B-Instruct-2512
hf download BAAI/bge-m3
docling-tools models download -o models/docling
```

Dans `.env` : `LLM_BACKEND=vllm`, `EMBEDDING_BACKEND=bge-m3`, `PDF_PARSER=docling`, `DOCLING_ARTIFACTS_PATH=models/docling`. Puis :

```bash
docker compose --profile gpu up -d vllm    # réseau isolé : joignable par les conteneurs, pas depuis l'hôte
supportai ingest                           # détecte le changement de modèle et réindexe tout
```

Toute API compatible OpenAI fonctionne (`LLM_BASE_URL`), à condition que son adresse soit privée. Il faut ensuite calibrer `N2_MIN_SIMILARITY` : la valeur 0,55 est un point de départ, pas une mesure.

**SharePoint** : `infra/azure/setup_sharepoint_app.sh` crée l'application Entra ID avec le seul droit `Sites.Selected`. Puis `DOCUMENT_SOURCE=sharepoint`.

**Zendesk** : renseigner les variables `ZENDESK_*`, créer un webhook vers `/webhooks/zendesk` et un déclencheur « ticket créé ou commenté par le client » avec le corps `{"ticket_id": "{{ticket.id}}"}`.

## Choix techniques

- **Routage sans LLM.** La règle appliquée est enregistrée et rejouable. Un ticket qui évoque un blessé, une fumée ou la neutralisation d'une sécurité part directement à un humain, sans brouillon.
- **Recherche hybride.** Vecteurs, plein texte et codes exacts (`F0003`, `SRVO-050`) fusionnés par rang (RRF). PostgreSQL n'a pas d'IDF : `lexeme_stats` le calcule pour ne garder que les 10 termes les plus rares de la requête. Sur 23 manuels, la recherche textuelle est passée de 1 642 à 13 ms (médiane).
- **Sorties contraintes, puis vérifiées.** JSON Schema côté vLLM, Pydantic côté application. Ensuite, sans LLM : les citations doivent exister, et chaque valeur avec unité (`4,5 Nm`) doit figurer dans une source citée.
- **Pas de double envoi.** Un envoi au résultat incertain (délai dépassé) n'est jamais relancé automatiquement. Si le client écrit pendant la relecture, l'ancien brouillon est annulé.
- **Ingestion reprenable.** Les changements SharePoint et le curseur delta sont enregistrés dans la même transaction. Plusieurs `supportai ingest --no-sync` peuvent tourner en parallèle.

## Sécurité

- L'application refuse une adresse de LLM ou d'embeddings publique ; le conteneur vLLM n'a pas d'accès Internet ; le traçage LangSmith est coupé dans le code.
- Le filtre sortant masque e-mails, téléphones, IBAN, cartes, numéros de sécurité sociale, IP et liens internes. Il bloque secrets, mentions de confidentialité et noms listés dans `DLP_BLOCKED_TERMS`. Il s'applique avant la relecture et juste avant l'envoi.
- Les documents d'un dossier « Confidentiel » ne sont jamais fournis au LLM.
- Les outils de l'agent sont en lecture seule. La détection d'injection n'est qu'un signal pour le relecteur.

« Aucune donnée ne sort » concerne le LLM : Zendesk et SharePoint restent des services cloud.

## Mesures et tests

```bash
export TEST_DATABASE_URL=postgresql://support:support@localhost:5440/postgres
pytest -n 4                        # crée puis supprime ses propres bases
python scripts/download_benchmark.py && supportai eval-retrieval
supportai eval-routing
```

Résultats du 25/12/2026, **sans BGE-M3** (embeddings `hashing`), sur 1 000 questions et 103 documents :

| Recherche | hit@1 | hit@5 | hit@10 | MRR@10 |
|---|---|---|---|---|
| Texte (FTS + IDF) | 0,549 | 0,857 | 0,911 | 0,673 |
| Vecteur (substitut) | 0,318 | 0,589 | 0,690 | 0,434 |
| Hybride (substitut) | 0,458 | 0,753 | 0,853 | 0,578 |

L'hybride est ici moins bon que le texte seul, car le substitut vectoriel est faible. À refaire avec BGE-M3 avant toute conclusion.

Routage : 33 tickets sur 35 au niveau attendu, aucun ticket de sécurité manqué. Règles et tickets ont le même auteur : c'est un test de non-régression, pas une performance attendue en production.

## Limites connues

- Jamais exécuté avec Docling, BGE-M3 ou Ministral, ni sur un vrai Zendesk ou SharePoint : ces échanges sont testés avec des serveurs simulés.
- `pypdf` ne lit ni les tableaux ni les scans : ces PDF passent en `needs_ocr` et seront repris avec Docling.
- Les noms de personnes ne sont pas détectés par le filtre sortant.
- Les tickets restent dans les tables `reviews` et `checkpoints` : prévoir une durée de conservation (RGPD).

## Licence

Code sous [licence MIT](LICENSE). Elle ne couvre ni les manuels téléchargés, ni le jeu Industrial-Instruction (CC BY-NC 4.0), ni les modèles : aucun n'est inclus dans ce dépôt.
