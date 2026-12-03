# AGENTS.md — Guide Opérationnel & Référentiel Technique (`hello_fullRAG`)

Ce document constitue la source de vérité opérationnelle pour tout agent IA ou développeur intervenant sur ce dépôt.

---

## 1. Règle Impérative de Synchronisation avec `@STATE.md`

> **PROTOCOLE OBLIGATOIRE POUR TOUT AGENT IA :**
>
> 1. **Lecture préalable systématique** : Avant toute analyse, planification ou modification du dépôt, **lire intégralement `./STATE.md` (`@STATE.md`)**. Ce fichier contient l'état réel du pipeline, les dettes techniques critiques, les pièges d'exécution (effets de bord à l'import, conflits de configuration) et la feuille de route priorisée (`P0` → `P3`).
> 2. **Ne pas se fier au diagramme cible du `README.md` et ne jamais le modifier** : Le diagramme Mermaid présent dans `README.md` décrit une **architecture cible future** (logs Splunk, Drain3, Qdrant, `bge-reranker-v2` sur GPU NVIDIA A30, GPT-4o-mini, SSO JWT, SSE). **Ne modifiez jamais `README.md` ni son diagramme Mermaid.** L'implémentation réellement exécutée aujourd'hui est un RAG sur un catalogue CSV de cinéma français reposant sur **ChromaDB**, **BM25 en mémoire**, **Gemini 2.5 Flash / Ollama Mistral** et **Streamlit**, tel que documenté ci-dessous et dans `@STATE.md`.
> 3. **Choix VectorDB assumé (ChromaDB)** : Dans ce dépôt, **ChromaDB** (avec BM25) est conservé volontairement comme moteur local de prototypage rapide. Ne proposez ni n'effectuez aucune migration vers Qdrant.
> 4. **Mise à jour obligatoire après intervention** : Toute tâche qui modifie le code source, les tests, les Dockerfiles, la CI/CD, les dépendances ou l'architecture **DOIT** se conclure par :
>    - La mise à jour de `./STATE.md` (`@STATE.md`) : actualisation de l'état du pipeline, cochage/avancement des chantiers du plan d'action, mise à jour des métriques de tests/qualité et documentation des nouvelles décisions techniques.
>    - La mise à jour du présent `./AGENTS.md` si la stack, l'arborescence, les variables d'environnement ou les commandes d'exécution ont changé.

---

## 2. Stack Technique Exacte (Implémentation Réelle)

| Couche | Composant | Version / Modèle Exact | Fichier(s) de référence |
| :--- | :--- | :--- | :--- |
| **Langage & Base OS** | Python / Debian Slim | `Python 3.11` (`python:3.11-slim`) | `backend/Dockerfile`, `frontend/Dockerfile`, `.github/workflows/cicd.yml` |
| **API Backend** | FastAPI + Uvicorn + Pydantic | `fastapi==0.111.0`, `uvicorn==0.30.1`, `pydantic==2.7.4` | `backend/requirements.txt`, `backend/src/app.py` |
| **Frontend UI** | Streamlit + Requests | `streamlit==1.36.0`, `requests==2.32.3` | `frontend/requirements.txt`, `frontend/src/ui.py` |
| **Base Vectorielle** | ChromaDB (embarquée locale) | `chromadb==0.5.3` (SQLite + HNSW dans `data/chroma_db`, collection `documents`) | `backend/src/app.py`, `data/ingest_csv.py` |
| **Orchestration Retrieval** | LangChain + Recherche Hybride | `langchain==0.1.20`, `langchain-community==0.0.38`, `langchain-huggingface`, `rank_bm25` (`EnsembleRetriever` : BM25 `0.3` / `k=25` + Chroma `0.7` / `k=20`) | `backend/src/app.py`, `backend/src/config.py` |
| **Embeddings (Dense)** | SentenceTransformers / PyTorch | `sentence-transformers==3.0.1`, `torch` — Modèle `all-MiniLM-L6-v2` | `backend/src/config.py`, `data/ingest_csv.py` |
| **Reranking** | CrossEncoder | `BAAI/bge-reranker-base` | `backend/src/config.py`, `backend/Dockerfile` |
| **LLM Cloud** | Google Gemini API | `google-genai>=0.1.0` — Modèle `gemini-2.5-flash` | `backend/src/app.py`, `backend/src/query_rewriter.py` |
| **LLM Local** | Ollama (hôte externe Docker) | Modèle `mistral` via `http://host.docker.internal:11434` (`/api/generate` et `/v1`) | `backend/src/app.py`, `backend/src/guardrails/config.yml` |
| **Anonymisation PII** | Microsoft Presidio + spaCy | `presidio-analyzer>=2.2.354`, `presidio-anonymizer>=2.2.354`, `spacy>=3.7.4` (`fr_core_news_md` + regex `FR_PHONE_NUMBER`) | `backend/src/anonymizer.py` |
| **Guardrails (Input)** | NVIDIA NeMo Guardrails | `nemoguardrails`, `openai`, `nest_asyncio` (fichiers Colang `.co`) | `backend/src/guardrails/`, `backend/src/app.py` |
| **Mémoire Session** | Redis | Image `redis:alpine`, client `redis==5.0.1` (fenêtre de `4` tours, TTL `7200s`) | `docker-compose.yml`, `backend/src/app.py` |
| **Observabilité LLM** | Langfuse v2 + PostgreSQL | Image `langfuse/langfuse:2` + `postgres:16-alpine`, SDK `langfuse==2.53.9` | `docker-compose.yml`, `backend/src/app.py` |
| **Tracking Expériences** | MLflow | Image `ghcr.io/mlflow/mlflow:v2.12.1` (SQLite), SDK `mlflow>=2.12.1` | `docker-compose.yml`, `evaluation/evaluate_rag.py` |
| **Évaluation RAG** | Ragas (environnement séparé) | `ragas==0.4.3`, `langchain-classic==1.0.8`, `langchain-google-genai==4.4.0` | `requirements-dev.txt`, `evaluation/evaluate_rag.py` |
| **Qualité & CI** | GitHub Actions, Pytest, Flake8 | `pytest`, `flake8` (règles syntaxiques `E9,F63,F7,F82`) | `.github/workflows/cicd.yml`, `backend/tests/` |

---

## 3. Arborescence du Dépôt

```text
.
├── AGENTS.md                        # Présent guide opérationnel pour agents IA & développeurs
├── STATE.md                         # État technique réel, audit production & roadmap priorisée
├── README.md                        # Commandes mémo + Diagramme Mermaid de l'architecture CIBLE
├── docker-compose.yml               # Orchestration locale des 6 services (backend, frontend, redis, langfuse-web, langfuse-db, mlflow)
├── requirements-dev.txt             # Dépendances isolées pour l'évaluation RAGAS (hors conteneur backend)
├── .env                             # Secrets locaux (ignoré par Git : clés Gemini, Langfuse, etc.)
├── .gitignore                       # Exclusions Git (.env, data/raw/, data/chroma_db/, *.csv, *.json, evaluation/)
├── structure.txt                    # Snapshot textuel historique de l'arborescence
├── .github/
│   └── workflows/
│       └── cicd.yml                 # Pipeline CI : Flake8 minimal + Pytest + Build Docker Buildx (sans push)
├── backend/
│   ├── Dockerfile                   # Build 3 stages : base, prod (uvicorn), dev (pytest + uvicorn --reload)
│   ├── requirements.txt             # Dépendances Python de l'API RAG
│   ├── src/
│   │   ├── __init__.py
│   │   ├── app.py                   # Point d'entrée FastAPI (POST /chat) et orchestration complète du RAG
│   │   ├── config.py                # Paramètres statiques RAGConfig (k, poids hybrides, noms de modèles)
│   │   ├── anonymizer.py            # Détection et masquage PII via Presidio + spaCy fr_core_news_md
│   │   ├── query_rewriter.py        # Reformulation conversationnelle (anaphores) via Gemini ou Ollama
│   │   ├── hybrid_search.py         # [CODE MORT] Ancienne fonction non importée par app.py
│   │   └── guardrails/
│   │       ├── config.yml           # Config NeMo Guardrails (moteur openai pointant sur Ollama mistral)
│   │       ├── cinema.co            # Rails Colang du domaine cinéma français
│   │       └── exemple_colang_logs.co # [CONFLIT] Exemple Colang SOC/Logs chargé par erreur dans le même dossier
│   └── tests/
│       └── test_anonymizer.py       # Seuls tests unitaires existants (6 tests sur Presidio)
├── frontend/
│   ├── Dockerfile                   # Image mono-stage Streamlit (port interne 8501)
│   ├── requirements.txt             # Dépendances UI (streamlit, requests, python-dotenv)
│   └── src/
│       └── ui.py                    # Interface chat Streamlit (choix Gemini/Mistral, affichage sources)
├── data/
│   ├── ingest_csv.py                # Script offline d'indexation du CSV cinéma vers ChromaDB (CPU/GPU)
│   ├── echantillon.py               # Utilitaire d'extraction aléatoire de 100 lignes du CSV brut
│   ├── raw/                         # [Git-ignored] Sources CSV CNC (95 766 films de 1945 à 2025 + échantillon)
│   └── chroma_db/                   # [Git-ignored] Base persistante ChromaDB (chroma.sqlite3 + index HNSW)
└── evaluation/
    ├── README.md                    # Notes rapides sur les scripts d'évaluation
    ├── generate_testset.py          # Génération de questions synthétiques (4 typologies) via Gemini
    ├── generate_testset_mistral.py  # Génération de questions synthétiques via pool Ollama (Qwen/Mistral/DeepSeek)
    ├── evaluate_rag.py              # Campagne d'évaluation RAGAS via HTTP POST /chat + logs MLflow & Langfuse
    ├── *.json                       # [Git-ignored] Jeux de tests synthétiques générés localement
    └── rag_evaluation_results.csv   # [Git-ignored] Derniers résultats détaillés RAGAS
```

> **Note sur les dossiers parasites** : Les répertoires vides `backend/src/data/` et `backend/src/tests/` sur l'hôte sont des effets de bord des volumes imbriqués dans `docker-compose.yml` (`./backend/src:/app` combiné à `./data:/app/data` et `./backend/tests:/app/tests`). Ne pas y placer de code.

---

## 4. Variables d'Environnement

Le fichier `.env` à la racine (non versionné) et `docker-compose.yml` pilotent la configuration :

| Variable | Rôle | Défaut / Exemple en Compose |
| :--- | :--- | :--- |
| `GEMINI_API_KEY` | Clé API Google GenAI (`gemini-2.5-flash`) | Requis dans `.env` si `provider="gemini"` |
| `LANGFUSE_PUBLIC_KEY` | Clé publique projet Langfuse | Requis dans `.env` pour le tracing |
| `LANGFUSE_SECRET_KEY` | Clé secrète projet Langfuse | Requis dans `.env` pour le tracing |
| `LANGFUSE_HOST` | URL du serveur Langfuse | `http://langfuse-web:3000` (Compose) |
| `REDIS_HOST` | Hôte Redis pour la mémoire de session | `redis` (Compose) / `localhost` (local) |
| `MLFLOW_TRACKING_URI` | Serveur de tracking MLflow | `http://mlflow:5000` (Compose) / `http://localhost:5000` |
| `OLLAMA_HOST` | Endpoint Ollama pour Mistral & NeMo | `http://host.docker.internal:11434` (Compose) |
| `BACKEND_URL` | Endpoint FastAPI appelé par Streamlit | `http://backend:8000/chat` (Compose) |
| `USE_LOCAL_LLM` | Force Ollama dans `evaluate_rag.py` | `false` (`true` / `1` / `yes` pour activer) |

---

## 5. Commandes d'Exécution & Docker

### 5.1 Démarrage et gestion de la stack Docker Compose

```bash
# Construire et démarrer l'ensemble des 6 services en arrière-plan (backend en target: dev)
docker compose up --build -d

# Consulter les logs temps réel du backend FastAPI
docker compose logs -f backend

# Redémarrer uniquement le backend après modification hors rechargement auto
docker compose restart backend

# Arrêter tous les conteneurs (conserve les volumes nommés Postgres/MLflow et data/chroma_db)
docker compose down
```

**Ports exposés localement :**
- **API Backend (FastAPI / Swagger `/docs`)** : `http://localhost:8000`
- **Frontend (Streamlit)** : `http://localhost:8502`
- **Langfuse UI** : `http://localhost:3000`
- **MLflow UI** : `http://localhost:5000`
- **Redis** : `localhost:6379`

### 5.2 Build des images Docker par cible (`dev` vs `prod`)

```bash
# Build de l'image Backend de production
docker build --target prod -t rag-backend:prod ./backend

# Build de l'image Backend de développement (inclut pytest + uvicorn --reload)
docker build --target dev -t rag-backend:dev ./backend

# Build de l'image Frontend
docker build -t rag-frontend:latest ./frontend
```

### 5.3 Prérequis LLM Local (Ollama sur la machine hôte)

NeMo Guardrails (`backend/src/guardrails/config.yml`) et le provider `"mistral"` requièrent Ollama actif sur l'hôte :

```bash
ollama serve
ollama pull mistral
```

### 5.4 Ingestion des données CSV dans ChromaDB

```bash
# Via le conteneur backend (monte ./data dans /app/data)
docker compose run --rm backend python3 data/ingest_csv.py

# Ou en local depuis la racine du dépôt (environnement Python configuré)
python data/ingest_csv.py
```

### 5.5 Exécution des Tests et du Linting

```bash
# Exécuter les tests unitaires dans le conteneur dev
docker compose exec backend pytest tests/ -v

# Exécuter les tests unitaires en local depuis la racine du dépôt
PYTHONPATH=backend/src pytest backend/tests/ -v

# Vérification syntaxique Flake8 identique à la CI GitHub Actions
flake8 . --count --select=E9,F63,F7,F82 --show-source --statistics
```

### 5.6 Évaluation RAG (RAGAS + MLflow + Langfuse)

Nécessite que la stack (`backend`, `mlflow`, `langfuse-web`) soit démarrée et un environnement dédié (conflits de versions entre `ragas==0.4.3` et `backend/requirements.txt`) :

```bash
# Dans un environnement virtuel dédié à l'évaluation :
pip install -r requirements-dev.txt
python evaluation/evaluate_rag.py
```

---

## 6. Garde-fous pour le Développement et le Refactoring

1. **Attention au `PYTHONPATH`** : `backend/src/app.py` utilise actuellement des imports plats (`from anonymizer import sanitize_input`, `from query_rewriter import rewrite_query`). Toujours définir `PYTHONPATH=backend/src` lors des exécutions locales de tests ou scripts backend tant que le packaging standard (`pyproject.toml`) n'est pas en place.
2. **Effets de bord à l'import** : Dans l'état actuel (voir `@STATE.md` Partie 2), importer `backend/src/app.py`, `data/ingest_csv.py` ou `evaluation/evaluate_rag.py` déclenche immédiatement des connexions réseau (MLflow, Langfuse, Redis) et le chargement de modèles lourds PyTorch/ChromaDB. Ne jamais importer ces modules dans un test unitaire avant d'avoir réalisé le découplage prévu en **Phase P0** de `@STATE.md`.
3. **Protection des secrets et données** : Ne jamais commiter `.env`, de clés API en clair, ni les binaires volumineux de `data/chroma_db/` ou `data/raw/`.
