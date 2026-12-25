FROM python:3.12-slim
ARG EXTRAS=""
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PIP_NO_CACHE_DIR=1
WORKDIR /app
COPY pyproject.toml ./
COPY src ./src
COPY sql ./sql
COPY data/macros.yaml data/tickets_synthetiques.jsonl data/tickets_resolus_synthetiques.jsonl ./data/
# Installation éditable : le code lit sql/ et data/ à la racine du projet.
RUN pip install -e ".${EXTRAS}" && useradd --uid 1000 --create-home app
USER app
EXPOSE 8787
CMD ["supportai", "serve", "--host", "0.0.0.0"]
