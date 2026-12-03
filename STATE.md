# STATE.md — Diagnostic d'Architecture & Feuille de Route « Production Entreprise »

- **Dernière mise à jour** : `2026-12-03`
- **Branche auditée** : `read_agent_antigravity` (commit `d23d478`)
- **Niveau de maturité global** : **POC / Prototype Avancé (TRL 4) — Non prêt pour la production entreprise**
- **Référentiel opérationnel associé** : Voir [`./AGENTS.md`](./AGENTS.md)

| Axe d'Audit | Maturité Actuelle | Verdict Synthétique |
| :--- | :---: | :--- |
| **1. Architecture & Pipeline Runtime** | 🟠 **Faible / POC** | Divergence majeure avec la cible `README.md` ; BM25 intégralement chargé en RAM ; route `async` bloquante ; conflit actif dans NeMo Guardrails. |
| **2. Testabilité & Évaluation RAG** | 🔴 **Critique** | Couplage fort et instanciation globale à l'import ; 1 seul fichier de test unitaire (`anonymizer`) ; 0 test d'intégration ; évaluation RAGAS hors CI et bridée à 3 questions. |
| **3. CI/CD, Qualité, Sécurité & Docker** | 🔴 **Critique** | Linting réduit aux erreurs de syntaxe ; 0 typage statique ; secrets en clair dans `docker-compose.yml` ; 0 scan CVE/secrets ; faux multi-stage Docker exécuté en `root`. |

---

## Partie 1 — État Actuel du Pipeline RAG (Ce qui tourne réellement et comment)

### 1.1 Écart majeur entre la cible documentée (`README.md`) et le code exécuté

Le diagramme d'architecture de `README.md` décrit une **cible d'investigation de logs SOC (Splunk → Qdrant → GPU A30 → GPT-4o-mini)** qui **ne correspond pas** au code actuellement déployé. Le dépôt exécute en réalité un démonstrateur RAG sur le catalogue CNC des films sortis en France (`1945–2025`, `95 766` entrées), avec plusieurs reliquats hybrides entre les deux domaines :

| Brique Fonctionnelle | Architecture Cible (`README.md`) | Implémentation Réelle dans le Code |
| :--- | :--- | :--- |
| **Source & Ingestion** | Logs Splunk (5000 sourcetypes), Drain3, Regex CIM | CSV statique de `95 766` films (`data/ingest_csv.py`), concaténation `Clé: Valeur` + phrases synthétiques |
| **Base Vectorielle** | **Qdrant** (collection unique + filtres payload) | **ChromaDB `0.5.3` embarquée** sur disque local (`data/chroma_db/chroma.sqlite3`, sans serveur dédié) |
| **Recherche Hybride** | Fusion RRF native Qdrant (Dense + Sparse BM25) | `EnsembleRetriever` LangChain : `Chroma` (`k=20`, `0.7`) + **`BM25Retriever` reconstruit en RAM** (`k=25`, `0.3`) |
| **Embeddings & Reranker** | Bi-encodeur + `BAAI/bge-reranker-v2` sur GPU A30 | `all-MiniLM-L6-v2` (modèle anglophone) + `BAAI/bge-reranker-base` sur CPU par défaut en Docker |
| **LLM Génération** | Cloud `GPT-4o-mini` | `gemini-2.5-flash` (SDK `google-genai`) ou `mistral` local via Ollama (`/api/generate`) |
| **Sécurité & Guardrails** | SSO JWT + Presidio + NeMo Input **et** Output (ancrage) | **Aucune auth API** ; Presidio actif en entrée ; NeMo **uniquement en entrée** (cassé par un conflit Colang) |
| **Transport & Télémétrie** | Streaming SSE + Background Tasks Redis/Langfuse | Réponse HTTP JSON synchrone bloquante ; écriture Redis et `langfuse.flush()` synchrones sur le fil principal |

### 1.2 Topologie des services et flux d'exécution réel

L'orchestration locale (`docker-compose.yml`) démarre **6 conteneurs** (`backend` `:8000`, `frontend` Streamlit `:8502`, `redis` `:6379`, `langfuse-web` `:3000`, `langfuse-db` Postgres 16, `mlflow` `:5000`) et s'appuie sur un démon **Ollama externe sur l'hôte** (`host.docker.internal:11434`).

1. **Ingestion Offline (`data/ingest_csv.py`)** :
   - Charge `data/raw/liste-des-films-sortis-dans-les-salles-de-cinema-en-france-de-1945-a-2025.csv` via Pandas, supprime puis recrée la collection `documents` dans `data/chroma_db`.
   - Enrichit chaque ligne avec des variantes textuelles autour de `Titre` et `Réalisation`, calcule les vecteurs par lots de `256` avec `SentenceTransformer("all-MiniLM-L6-v2")` (GPU CUDA si détecté, sinon CPU) et insère dans ChromaDB.
2. **Pipeline Runtime (`POST /chat` dans `backend/src/app.py`)** :
   - **Anonymisation PII (`anonymizer.py`)** : Analyse la question en français (`fr_core_news_md` + regex téléphone FR) et masque `EMAIL_ADDRESS`, `PHONE_NUMBER`, `FR_PHONE_NUMBER`, `IBAN_CODE`, `CREDIT_CARD`, `IP_ADDRESS` (seuil `0.6`), en conservant volontairement les noms de personnes et lieux.
   - **Filtrage d'intention (`nemoguardrails`)** : Appelle `rails.generate_async()` avant le RAG et bloque la requête uniquement si la chaîne exacte `"strictement dédié au cinéma"` figure dans la réponse.
   - **Mémoire de session (`Redis`)** : Lit la clé `session:{session_id}` (liste JSON des 4 derniers échanges, soit 8 messages max, TTL `7200s`).
   - **Réécriture de requête (`query_rewriter.py`)** : Si un historique existe, reformule la question via Gemini ou Ollama (`timeout=5s`) pour résoudre les pronoms, avec repli sur la requête initiale en cas d'erreur.
   - **Retrieval Hybride & Reranking** : Interroge `EnsembleRetriever` (`BM25` + `Chroma`), puis ré-ordonne tous les candidats avec `CrossEncoder("BAAI/bge-reranker-base")` en conservant les **6 premiers documents**.
   - **Génération & Traçabilité** : Construit un prompt incluant un `user_profile` métier, l'historique et les 6 sources, interroge Gemini ou Ollama, sauvegarde le tour dans Redis et expédie la trace vers Langfuse.

### 1.3 Dysfonctionnements critiques et goulets d'étranglement identifiés dans l'existant

- **Conflit bloquant dans NeMo Guardrails (`backend/src/guardrails/`)** : `RailsConfig.from_path("./guardrails")` charge automatiquement **tous** les fichiers `.co` du dossier, fusionnant `cinema.co` (qui autorise les films) et `exemple_colang_logs.co` (qui classe explicitement les films comme `"Quel est le résumé du film Matrix ?"` en hors-sujet et renvoie un refus d'analyste SOC !). De plus, comme `app.py:L251` ne teste que la sous-chaîne `"strictement dédié au cinéma"`, un refus issu de `exemple_colang_logs.co` n'est pas détecté et déclenche quand même tout le pipeline RAG. Enfin, `guardrails/config.yml` impose Ollama (`mistral`) en dur : si Ollama est arrêté sur l'hôte, l'appel plante en HTTP 500 même lorsque l'utilisateur a sélectionné `provider="gemini"`.
- **Anti-pattern mémoire majeur sur BM25 (`app.py:L96-103`)** : Au démarrage, `all_data = vectorstore.get()` extrait **l'intégralité des 95 766 documents et métadonnées de ChromaDB en RAM Python** pour instancier `BM25Retriever.from_documents(all_docs)`. Cette architecture empêche tout passage à l'échelle (duplication mémoire par worker Uvicorn/Gunicorn, démarrage lent, index BM25 figé jusqu'au redémarrage du conteneur).
- **Blocage complet de l'Event Loop Asyncio (`app.py:L214`)** : L'endpoint est déclaré `async def handle_chat`, mais exécute de bout en bout des opérations **synchrones bloquantes** sur la boucle d'événements principale : NLP spaCy/Presidio, client `redis.Redis` synchrone, `requests.post` synchrone (**sans aucun `timeout` à la ligne 187** lors de l'appel Ollama !), inférence PyTorch CPU/GPU (`embeddings` + `CrossEncoder.predict`), SDK Gemini synchrone et `langfuse.flush()` synchrone. Sous charge concurrente, une seule requête gèle toutes les autres connexions de l'instance.
- **Incohérences fonctionnelles et code mort** :
  - Le paramètre `request.top_k` du contrat `ChatRequest` (`5` par défaut, `10` envoyé par Streamlit `ui.py:L54`) est **totalement ignoré** au profit d'un découpage codé en dur `scored_docs[:6]` (`app.py:L159`).
  - Un **faux score positif automatique** (`qualite_rag_demo = 1`) est envoyé à Langfuse sur 100 % des requêtes (`app.py:L323-328`), faussant les tableaux de bord d'observabilité.
  - **MLflow** est configuré au boot de `app.py:L35-37` mais n'est jamais appelé dans le backend.
  - `backend/src/hybrid_search.py` est du **code mort** non importé (avec `'device': 'cuda'` codé en dur).
  - `frontend/src/ui.py:L55-60` injecte en dur un profil `"Thomas / Analyste SOC / Cybersécurité"` pour poser des questions sur le cinéma.
  - `data/ingest_csv.py:L66-69` inverse aveuglément les valeurs à deux mots, générant la phrase bruitée `"Réalisé par renseigné Non"` lorsque `Réalisation` vaut `"Non renseigné"` (visible dans les contextes d'évaluation) et ne nettoie pas les espaces insécables `\xa0`.

---

## Partie 2 — Audit de Testabilité

### 2.1 Couplage fort et effets de bord à l'import (`Import-Time Side Effects`)

Le code souffre d'un couplage architectural fort qui rend les composants **impossible à isoler ou mocker proprement** :

1. **Instanciation globale à l'import dans `backend/src/app.py` (lignes 29–115)** :
   Aucun cycle de vie FastAPI (`lifespan`), aucune factory (`create_app()`) ni injection de dépendances (`Depends`) n'est utilisé. Un simple `from app import app` dans un test déclenche immédiatement :
   - Un appel HTTP réseau vers MLflow (`mlflow.set_experiment("RAG_Cinema_Experiment")`, ligne 37) qui bloque ou échoue si le serveur MLflow n'est pas joignable.
   - L'initialisation de `Langfuse()`, `redis.Redis()`, `genai.Client()` et `LLMRails()` (dépendant du chemin relatif `./guardrails`, qui casse si `pytest` est lancé hors de `backend/src`).
   - Le téléchargement et le chargement en RAM/VRAM des poids PyTorch `all-MiniLM-L6-v2` et `BAAI/bge-reranker-base` (~1,1 Go), ainsi que l'ouverture de `./data/chroma_db` et le chargement complet de BM25.
2. **Scripts exécutables au niveau module sans encapsulation** :
   `data/ingest_csv.py`, `evaluation/evaluate_rag.py`, `evaluation/generate_testset.py` et `evaluation/generate_testset_mistral.py` sont écrits à 100 % dans le scope global, **sans fonctions métier réutilisables ni garde `if __name__ == "__main__":`**. Importer une logique d'ingestion ou d'évaluation exécute immédiatement la suppression de la base ChromaDB ou les appels payants aux LLM.
3. **Appels directs aux SDKs et au matériel sans couche d'abstraction** :
   - Les appels à ChromaDB, Redis, `google-genai`, `requests.post` (Ollama), `CrossEncoder` et `Langfuse` sont directement imbriqués dans les fonctions de route. Il n'existe aucun protocole (` typing.Protocol` / ABC) permettant de substituer un `FakeVectorStore`, un `MockLLMClient` ou un `InMemorySessionStore`.
   - La gestion GPU/CPU est dispersée et incohérente (`os.environ.get("CUDA_VISIBLE_DEVICES")` dans `app.py:L89`, `torch.cuda.is_available()` dans `ingest_csv.py:L17`, `'device': 'cuda'` forcé en dur dans `hybrid_search.py:L11`), sans conteneurisation NVIDIA Container Toolkit ni serveur d'inférence découplé. *(Note : Qdrant mentionné dans le `README.md` n'est pas encore implémenté ; le couplage actuel porte sur `ChromaDB` en accès fichier direct).*
4. **Fragilité du packaging Python** :
   Absence de `pyproject.toml` installable en mode éditable (`pip install -e .`), compensée par des manipulations manuelles de `sys.path.append(...)` (`app.py:L21`, `evaluate_rag.py:L13`) et des blocs `try: from src.config ... except ModuleNotFoundError: from config ...` (`app.py:L39-42`).

### 2.2 Quasi-absence de tests unitaires

- **Existant** : Un unique fichier `backend/tests/test_anonymizer.py` contenant **6 tests** sur `sanitize_input` (emails, téléphones FR, conservation des noms/lieux/années). Même ce test charge réellement le modèle spaCy `fr_core_news_md` (~45 Mo) à l'import de `anonymizer.py`.
- **Zones à 0 % de couverture unitaire** :
  - `backend/src/query_rewriter.py` : 0 test (résolution d'anaphores, timeout Ollama, fallback en cas d'exception API, historique vide).
  - `backend/src/app.py` : 0 test (construction du prompt, fenêtrage glissant Redis `WINDOW_SIZE * 2`, tri des scores du reranker, codes d'erreur HTTP 400/404/500, logique de détection NeMo).
  - `data/ingest_csv.py` & `data/echantillon.py` : 0 test (parsing CSV, enrichissement sémantique, cas limites `"Non renseigné"`, encodages).
  - `frontend/src/ui.py` : 0 test (AppTest Streamlit, gestion des erreurs réseau backend).

### 2.3 Absence totale de tests d'intégration et de contrat API

- Aucun test API via `fastapi.testclient.TestClient` ou `httpx.AsyncClient`.
- Aucun endpoint de supervision `/health` (liveness) ou `/ready` (readiness vérifiant Redis, base vectorielle et modèles).
- Aucun test d'intégration validant les rails Colang (`cinema.co`) : un seul test automatisé envoyant une question cinéma et une question hors-sujet aurait immédiatement détecté la régression causée par `exemple_colang_logs.co`.
- Aucun test de résilience (panne Redis, indisponibilité Ollama, erreur 429 Gemini, base vectorielle vide).

### 2.4 Diagnostic de l'évaluation RAG (`evaluation/`)

Bien qu'une ébauche pertinente autour de **RAGAS** (`context_precision`, `context_recall`, `faithfulness`, `answer_relevancy`) couplée à MLflow et Langfuse existe dans `evaluation/evaluate_rag.py`, elle **n'est ni reproductible ni exploitable en standard entreprise** :

1. **Datasets d'évaluation exclus du contrôle de version** : `.gitignore` (lignes 24–29) ignore globalement `*.csv`, `*.json` et `evaluation/`. Aucun *Golden Dataset* de référence n'est versionné dans Git (`git ls-files` n'en contient aucun), rendant l'évaluation impossible à rejouer sur un environnement neuf ou en CI.
2. **Bride de debug oubliée en dur** : `evaluate_rag.py:L83` écrase systématiquement le dataset avec `testset = testset[:3]` (`MODE TEST SANS ATTENTE`).
3. **Biais méthodologique sur les requêtes conversationnelles** : Les générateurs créent une catégorie `"conversationnelle"` contenant des pronoms sans référent (`"En quelle année est-il sorti ?"`), mais `evaluate_rag.py:L108` génère un `unique_session_id = str(uuid.uuid4())` vierge à chaque question sans pré-injecter de tour précédent dans Redis, rendant ces questions structurellement insolubles.
4. **Dette de dépendances bloquante** : `requirements-dev.txt` désactive explicitement l'héritage du backend (`# pas d'héritage car pb ragas`) et `evaluate_rag.py:L30-33` injecte un faux module `ChatVertexAI` dans `sys.modules` pour contourner un crash d'import.
5. **Absence de *Quality Gates*** : Aucun seuil d'acceptation automatisé (code retour non-zéro si `faithfulness < 0.85`), aucune évaluation de sécurité (taux de blocage Prompt Injection / Red-Teaming, rappel/précision PII) ni de performance (latence TTFT / P95, coût tokens).

---

## Partie 3 — Audit CI/CD, Qualité Logicielle, Sécurité & Docker

### 3.1 Linting, formatage et hygiène du code

- Dans `.github/workflows/cicd.yml:L34`, Flake8 est restreint à `--select=E9,F63,F7,F82` (erreurs de syntaxe Python et variables non définies uniquement).
- **Absence totale** de linter moderne (`ruff`), de formateur automatique (`ruff format` / `black`), de tri des imports (`isort`) et de hooks locaux `pre-commit`.
- Conséquences directes déjà visibles dans le code : double import identique `from anonymizer import sanitize_input` dans `app.py` (lignes 23 et 45), import inutilisé `import re` dans `ingest_csv.py`, commentaires de debug laissés en production (`# <--- MODIFIÉ ICI`, `# --- Nemo the fish ---`), fichier mort `hybrid_search.py`.

### 3.2 Absence de typage statique strict

- Aucun outil d'analyse statique de types (`mypy`, `pyright`) n'est installé ni exécuté.
- Typage incomplet et implicite dans les signatures critiques (`chat_history: list` non typé dans `query_rewriter.py`, `gemini_client=None` assimilé à `Any`).
- `backend/src/config.py` utilise une classe Python brute `RAGConfig` sans types ni validation des variables d'environnement au démarrage (`pydantic-settings` absent).

### 3.3 Audit de Sécurité (Secrets, Dépendances, Conteneurs & API)

- **Secrets codés en clair dans Git (`docker-compose.yml`)** :
  - `POSTGRES_PASSWORD=langfuse_password` (lignes 59 et 71)
  - `NEXTAUTH_SECRET=un_secret_tres_long_et_securise_123456789` (ligne 61)
  - `SALT=un_autre_secret_pour_le_sel_123456789` (ligne 62)
  - Absence de fichier `.env.example` pour documenter les variables sensibles sans exposer de secrets, et absence de scanner de secrets (`gitleaks`, `trufflehog`) en CI.
- **Dépendances non verrouillées et non auditées (Supply Chain)** :
  - Versions libres dans `backend/requirements.txt` (`torch`, `langchain-huggingface`, `rank_bm25`, `pandas`, `nemoguardrails`, `openai`, `nest_asyncio`) et bornes ouvertes `>=` (`mlflow`, `presidio-*`, `spacy`, `google-genai`). Aucun fichier de verrouillage reproductible (`uv.lock` / `poetry.lock` / hashes pip).
  - Absence totale d'outils SCA/SAST : ni `pip-audit`, ni `bandit`, ni `Dependabot`/`Renovate`, ni scan d'images conteneurs (`trivy` / `grype`).
- **Vulnérabilités d'exposition Runtime** :
  - **Zéro authentification** sur `POST /chat` (n'importe quel appelant peut forger `user_profile.role` et `user_profile.clearance` dans le corps JSON), sur Redis (`0.0.0.0:6379` sans mot de passe) et sur MLflow (`0.0.0.0:5000` sans contrôle d'accès).
  - Désactivation explicite des protections Web dans `frontend/Dockerfile:L16-17` : `--server.enableCORS=false` et `--server.enableXsrfProtection=false`.
  - Divulgation d'erreurs internes aux clients dans `app.py:L343` : `raise HTTPException(status_code=500, detail=str(e))` retourne le message brut des exceptions internes (chemins fichiers, URLs internes, traces SQL/SDK).

### 3.4 Audit des Dockerfiles et du Build Multi-Stage

- **Absence totale de `.dockerignore`** (racine, `backend/`, `frontend/`) : Le contexte de build embarque les caches locaux (`__pycache__`, `.pytest_cache`) et les répertoires parasites créés par les bind-mounts imbriqués (`backend/src/data`, `backend/src/tests` appartenant à `nobody:nogroup`).
- **Faux Multi-Stage Build dans `backend/Dockerfile`** :
  - Le fichier définit `base`, `prod` et `dev`, mais **n'isole pas la phase de compilation (`builder`) de l'image d'exécution (`runtime`)**.
  - Le stage `prod` hérite directement de `base` (`FROM base AS prod`), embarquant en production le compilateur `build-essential` (`gcc`, `g++`, `make` — lourdeur et surface d'attaque inutile) ainsi que la distribution PyTorch complète incluant plusieurs gigaoctets de bibliothèques CUDA alors même que le conteneur n'est pas configuré pour le GPU dans `docker-compose.yml`.
  - `frontend/Dockerfile` est purement **mono-stage**.
- **Exécution en utilisateur `root` (UID 0)** : Ni `backend/Dockerfile` ni `frontend/Dockerfile` ne créent ou n'activent un utilisateur système non-privilégié (`USER appuser`), et aucun `HEALTHCHECK` Docker n'est défini sur l'API ou l'UI.
- **Gestion incomplète et non reproductible des modèles ML** :
  - `backend/Dockerfile:L18` télécharge `BAAI/bge-reranker-base` sans épingler de révision Git/SHA HuggingFace, mais **oublie de pré-télécharger `all-MiniLM-L6-v2`**, provoquant un téléchargement à chaud au premier démarrage du conteneur (bloquant en production entreprise sans accès Internet sortant / proxy strict).

### 3.5 Limites du pipeline CI/CD actuel (`.github/workflows/cicd.yml`)

- Déclenchement limité à `main` (aucune validation sur les branches de travail avant création de PR).
- Pas de mesure de couverture (`pytest-cov`) ni de seuil minimal bloquant.
- Téléchargement complet de `torch`, `spacy fr_core_news_md` et `BAAI/bge-reranker-base` à chaque exécution CI sans cache Buildx GitHub Actions (`cache-from: type=gha`), allongeant fortement les temps de build.
- Aucun test du `frontend`, aucun tag/signature d'image, aucune publication vers un registre d'entreprise (CD inexistante).

---

## Partie 4 — Plan d'Action Priorisé vers le Standard « Production Entreprise »

### Phase P0 — Hygiène Critique, Corrections Bloquantes & Découplage Architectural (Semaine 1)
*Objectif : Éliminer les bugs actifs en runtime, supprimer les secrets exposés et rendre le code modulaire et testable sans effets de bord à l'import.*

1. **Assainissement Sécurité & Docker immédiat** :
   - Créer `.env.example` et externaliser tous les secrets codés en dur de `docker-compose.yml` (`POSTGRES_PASSWORD`, `NEXTAUTH_SECRET`, `SALT`, mot de passe Redis `--requirepass`).
   - Ajouter `.dockerignore` (racine, `backend/`, `frontend/`) excluant `__pycache__`, `.pytest_cache`, `.git`, `.env`, `tests/`.
   - Restructurer les volumes de `docker-compose.yml` (monter `./backend/src:/app/src` au lieu de `/app`) et supprimer les dossiers parasites `backend/src/data`, `backend/src/tests` et `backend/src/hybrid_search.py`.
2. **Correction des bugs critiques du pipeline runtime (`backend/src/`)** :
   - Déplacer `exemple_colang_logs.co` hors de `backend/src/guardrails/` pour lever le conflit avec `cinema.co`, typer structurément le statut de blocage Guardrails (au lieu du test sur sous-chaîne) et gérer proprement l'indisponibilité d'Ollama sans crash 500.
   - Respecter `request.top_k` (borné via `pydantic.Field(ge=1, le=20)`) dans `run_reranking`, supprimer le score factice `qualite_rag_demo=1`, ajouter des `timeout` explicites sur tous les appels HTTP/LLM et masquer les détails d'exceptions internes dans les réponses HTTP 500 (journalisation structurée JSON côté serveur).
   - Rendre l'exécution FastAPI réellement non-bloquante : `redis.asyncio`, `httpx.AsyncClient`, client Gemini asynchrone (`client.aio`), et délégation des inférences CPU/GPU (Presidio, Reranker) à un threadpool dédié (`asyncio.to_thread`) ; retirer `langfuse.flush()` du chemin critique requête par requête.
3. **Inversion de dépendances & Suppression des effets de bord à l'import** :
   - Introduire `pydantic-settings` (`BaseSettings`) dans `config.py` pour typer et valider toute la configuration.
   - Définir des interfaces (`Protocol`) pour `VectorStorePort`, `LLMProviderPort`, `RerankerPort`, `SessionStorePort` et `GuardrailsPort`.
   - Déplacer toutes les initialisations (modèles, clients DB/API) dans le gestionnaire `lifespan` d'une factory `create_app()` et injecter les services via `fastapi.Depends`.
   - Encapsuler `data/ingest_csv.py` (en corrigeant le cas `"Non renseigné"` et la normalisation Unicode `\xa0`) et `evaluation/*.py` dans des fonctions pures protégées par `if __name__ == "__main__":`.

> **Critères d'acceptation P0** : `import backend.src.app` s'exécute en `< 200 ms` hors-ligne sans charger PyTorch ni contacter Redis/MLflow ; zéro secret en clair dans `docker-compose.yml` ; NeMo bloque 100 % des requêtes hors-sujet testées sans faux négatif lié à `exemple_colang_logs.co`.

---

### Phase P1 — Socle Qualité, Suite de Tests Complète & Durcissement CI/Docker (Semaines 2–3)
*Objectif : Garantir la non-régression automatisée, le typage strict, des images de production durcies et une pipeline DevSecOps bloquante.*

1. **Standardisation du packaging et de la qualité Python** :
   - Adopter `pyproject.toml` + `uv` (avec `uv.lock` déterministe séparant les groupes `prod`, `dev`, `eval` et variantes PyTorch CPU vs CUDA).
   - Configurer `ruff` (règles `E`, `F`, `I`, `B`, `UP`, `S`, `SIM` + formatage), `mypy --strict` et `.pre-commit-config.yaml`.
2. **Pyramide de tests unitaires et d'intégration** :
   - **Tests unitaires rapides (sans réseau ni GPU)** : `query_rewriter`, `anonymizer`, logique d'orchestration RAG, construction de prompts, gestion fenêtre Redis (`fakeredis`), parsing/nettoyage CSV d'ingestion. Cible : **`>= 80 %` de couverture** (`pytest-cov`).
   - **Tests d'intégration API** : Endpoints `GET /health`, `GET /ready` et `POST /chat` via `httpx.AsyncClient` + `app.dependency_overrides`, incluant les cas d'erreur (400, 404, 422, 503) et les tests dédiés des rails Colang.
3. **Vrais Dockerfiles Multi-Stage durcis** :
   - Refactoriser `backend/Dockerfile` et `frontend/Dockerfile` en **vrai multi-stage `builder` → `runtime`** (`python:3.11-slim` sans `build-essential` ni compilateurs dans l'image finale), exécution sous utilisateur non-privilégié (`USER 10001`), `HEALTHCHECK` natifs, réactivation de `enableXsrfProtection=true` sur Streamlit, et pré-téléchargement reproductible (révision SHA épinglée) de **tous** les modèles locaux (`fr_core_news_md`, `all-MiniLM-L6-v2`, reranker) pour supporter un déploiement air-gapped.
4. **Pipeline CI DevSecOps complet (`.github/workflows/cicd.yml`)** :
   - Exécution sur tous les `push` et `pull_request` : `gitleaks` (secrets), `ruff check` & `ruff format --check`, `mypy`, `bandit` (SAST), `pip-audit` (SCA Python), `pytest --cov --cov-fail-under=80`, `hadolint` (Dockerfiles), build multi-stage avec cache GitHub Actions (`type=gha`) et scan d'image `trivy` bloquant sur les CVE `CRITICAL` / `HIGH` corrigibles.

> **Critères d'acceptation P1** : Pipeline CI verte en `< 5 min` avec cache ; couverture `>= 80 %` ; `0` vulnérabilité `CRITICAL/HIGH` non traitée ; taille de l'image `backend:prod` réduite de `> 50 %` et tournant sans droits `root`.

---

### Phase P2 — Scalabilité du Moteur RAG & Industrialisation de l'Évaluation (Semaines 4–6)
*Objectif : Optimiser l'architecture autour de ChromaDB + BM25, découpler l'inférence des modèles et instaurer des Quality Gates scientifiques sur la pertinence RAG.*

1. **Optimisation de ChromaDB + BM25 (Choix VectorDB assumé)** :
   - Conserver **ChromaDB + BM25** comme moteur local de prototypage rapide.
   - Optimiser l'empreinte mémoire et les performances d'indexation (ex. modèles multilingues adaptés au français type `BAAI/bge-m3` ou `intfloat/multilingual-e5-base`, persistance/cache de l'index BM25, ingestion incrémentale idempotente par identifiant métier `N° de visa` au lieu de supprimer toute la collection à chaque run).
2. **Découplage de l'inférence Modèles & Guardrails de Sortie** :
   - Déporter l'inférence d'embeddings et de reranking dans un microservice dédié optimisé GPU/CPU (ex. HuggingFace **Text Embeddings Inference — TEI** ou vLLM/Triton), permettant de scaler les workers FastAPI indépendamment de la VRAM.
   - Aligner NeMo Guardrails sur le même fournisseur LLM résilient que le pipeline et implémenter le **rail de sortie (Output Grounding / Self-Check Hallucination)** prévu dans l'architecture cible.
3. **Industrialisation de l'Évaluation RAG (CI Nightly / Release Gate)** :
   - Versionner dans `evaluation/datasets/` (exception explicite dans `.gitignore`) un **Golden Dataset** vérifié humainement (`>= 100` cas couvrant questions canoniques, bruitées, multi-critères, **scénarios multi-tours avec historique injecté**, injections de prompts et PII).
   - Résoudre le conflit de dépendances en isolant l'évaluateur dans son propre `pyproject.toml` / conteneur et retirer la bride `testset[:3]` ainsi que le monkey-patch `sys.modules`.
   - Automatiser un workflow GitHub Actions *Nightly / Pre-Release* bloquant si les métriques passent sous les seuils cibles : `faithfulness >= 0.85`, `context_recall >= 0.80`, `context_precision >= 0.75`, `pii_recall == 1.0`, `guardrail_block_rate >= 0.95` et suivi de la latence `P95`.

> **Critères d'acceptation P2** : Empreinte RAM d'un worker FastAPI constante (`< 300 Mo`) indépendamment du nombre de documents indexés ; campagne RAGAS complète reproductible en une commande avec Quality Gates bloquants.

---

### Phase P3 — Sécurité Entreprise, Streaming Temps Réel & Mise en Production (Semaines 7–8)
*Objectif : Sécuriser les accès multi-utilisateurs (RBAC/ABAC), fluidifier l'UX et industrialiser le déploiement continu.*

1. **Authentification OIDC/JWT & Contrôle d'accès documentaire (RBAC/ABAC)** :
   - Valider les jetons JWT SSO/OIDC dans un middleware FastAPI ; **supprimer `user_profile` du payload client** pour extraire l'identité, le rôle et le niveau d'habilitation (`clearance`) exclusivement depuis les claims signés du token et les appliquer en filtres obligatoires dans les requêtes de retrieval.
   - Isoler les réseaux Docker/Kubernetes (`frontend-net` vs `backend-internal-net` : ne jamais exposer Redis, Postgres ou la base vectorielle sur l'hôte) et ajouter du *rate-limiting* par utilisateur/IP (Redis token bucket).
2. **Streaming SSE & Télémétrie Asynchrone** :
   - Exposer `POST /api/v1/chat/stream` via `StreamingResponse` (Server-Sent Events) pour abaisser le *Time-To-First-Token (TTFT)* sous `1,5 s`, et adapter l'interface cliente + collecter les vrais feedbacks utilisateurs (`👍/👎`) vers `langfuse.score()`.
3. **Déploiement Continu (CD) & Observabilité d'Exploitation** :
   - Publication automatisée d'images versionnées SemVer et signées (`cosign`) vers un registre privé (GHCR / Harbor / Artifactory), manifestes Helm/Kustomize avec *Horizontal Pod Autoscaler*, métriques Prometheus/OpenTelemetry (latence par étape RAG, taux d'erreurs LLM, consommation tokens) et politiques de rétention RGPD sur Redis et Langfuse.

> **Critères d'acceptation P3** : Audit de sécurité validé (authentification JWT stricte, isolation réseau, zéro fuite PII/inter-tenant) ; TTFT P95 `< 1,5 s` en streaming ; déploiement reproductible zéro-downtime.

---

### Hors périmètre actuel

- **Migration vers Qdrant** : ChromaDB (avec BM25) est conservé volontairement comme moteur local de prototypage rapide. Aucune migration vers Qdrant n'est prévue ni à proposer.
- **Modification du `README.md`** : Le `README.md` (y compris son diagramme Mermaid Qdrant/Splunk/GPU illustrant l'architecture cible de production) ne doit jamais être modifié.
