# fullRAG
#
# docker compose up --build -d
# ctrl + c
# docker compose down
# docker compose restart backend
#
# docker compose run --rm backend python3 data/ingest_csv.py
#
# strusture
# tree -I "node_modules|.git|dist" > structure.txt
# code structure.txt


## Architecture RAG
```mermaid
flowchart TD
    %% Définition des styles
    classDef orchestrator fill:#005571,stroke:#fff,stroke-width:2px,color:#fff;
    classDef security fill:#8a002b,stroke:#fff,stroke-width:2px,color:#fff;
    classDef memory fill:#d64000,stroke:#fff,stroke-width:2px,color:#fff;
    classDef retrieval fill:#1a6b2c,stroke:#fff,stroke-width:2px,color:#fff;
    classDef llm fill:#4b1f6f,stroke:#fff,stroke-width:2px,color:#fff;
    classDef background fill:#444,stroke:#fff,stroke-width:2px,stroke-dasharray: 5 5,color:#fff;
    classDef ingestion fill:#004d40,stroke:#fff,stroke-width:2px,color:#fff;

    %% ==========================================
    %% 1. PIPELINE D'INGESTION (OFFLINE)
    %% ==========================================
    subgraph INGESTION ["📥 Pipeline d'Ingestion & Normalisation (Splunk -> Qdrant)"]
        direction TB
        Splunk[("Logs Splunk bruts<br>(5000 sourcetypes)")]:::ingestion
        
        RouterIngest{"Triage de Format"}:::ingestion
        DetParse["Parseur Déterministe<br>(JSON, XML, CSV)"]:::ingestion
        Drain3["Drain3 (ML Non-supervisé)<br>Extraction du Template Textuel"]:::ingestion
        
        CIM["Extraction Entités Universelles<br>(Regex: IPs, Users, Status)"]:::ingestion
        PayloadBuilder["Construction Payload Qdrant<br>(page_content + métadonnées)"]:::ingestion
        
        Splunk --> RouterIngest
        RouterIngest -- "Format Structuré" --> DetParse
        RouterIngest -- "Texte Brut / Syslog" --> Drain3
        DetParse --> CIM
        Drain3 --> CIM
        CIM --> PayloadBuilder
    end

    %% ==========================================
    %% 2. PIPELINE RUNTIME (INTERACTIF)
    %% ==========================================
    User([🧑‍💻 Utilisateur / Front-End]) 

    subgraph BACKEND ["⚙️ Orchestrateur FastAPI"]
        FastAPI["FastAPI (Async Workers)"]:::orchestrator
    end

    subgraph SECU_IN ["🛡️ Sécurité (Input)"]
        Presidio["Microsoft Presidio<br>(Anonymisation PII/Secrets)"]:::security
        NeMoIn["NeMo Guardrails<br>(Topical Rail / Intention)"]:::security
    end

    subgraph MEMORY ["🧠 Mémoire & Routage (Tour 2+)"]
        Redis[("Redis<br>(Historique brut - K derniers tours)")]:::memory
        Rewrite["LLM Réécriture / Self-Querying<br>(Extraction de Filtres CIM)"]:::memory
    end

    subgraph RETRIEVAL ["🔍 Recherche Hybride"]
        Embedding["SentenceTransformers<br>(Bi-Encodeur Dense)"]:::retrieval
        Qdrant[("Qdrant Vector DB<br>Collection Unique (Filtres Payload)")]:::retrieval
        RRF["Fusion RRF<br>(Dense + Sparse BM25)"]:::retrieval
        Reranker["BAAI/bge-reranker-v2<br>(GPU NVIDIA A30)"]:::retrieval
    end

    subgraph LLM_GEN ["🤖 Génération & Sécurité Sortie"]
        GPT["LLM Cloud<br>(GPT-4o-mini)"]:::llm
        NeMoOut["NeMo Guardrails<br>(Contrôle d'ancrage)"]:::security
    end

    subgraph OBS ["📊 Observabilité (Tâches de fond)"]
        Langfuse["Langfuse (Traces)"]:::background
        MLflow["MLflow (Tracking)"]:::background
    end

    %% Connexion Ingestion -> Base Vectorielle
    PayloadBuilder -- "Insertion Batch" --> Embedding
    Embedding -.-> Qdrant

    %% --- FLUX D'EXÉCUTION SYNCHRONE (CHAT) ---
    User -- "1. POST /api/chat<br>(SSO JWT)" --> FastAPI
    
    FastAPI -- "2. Nettoyage" --> Presidio
    Presidio --> NeMoIn
    NeMoIn --> FastAPI

    FastAPI -- "3. Check Session" --> Redis
    Redis -- "Si historique (Tour 2+)" --> Rewrite
    Rewrite -- "Requête reformulée + Filtres" --> Embedding
    Redis -- "Si Tour 1" --> Embedding
    
    Embedding -- "Requête vectorisée" --> Qdrant
    Qdrant -- "Top N candidats" --> RRF
    RRF --> Reranker
    Reranker -- "Top 3 Logs bruts" --> FastAPI

    FastAPI -- "4. Prompt Final<br>(Logs bruts + Historique + Question)" --> GPT
    GPT --> NeMoOut
    NeMoOut -- "Réponse sécurisée" --> FastAPI

    FastAPI -- "5. Streaming (SSE)" --> User

    %% --- FLUX ASYNCHRONE (Background Tasks) ---
    FastAPI -. "6a. RPUSH (Nouveau tour)<br>Repousse TTL" .-> Redis
    FastAPI -. "6b. Télémétrie" .-> Langfuse
    Langfuse -.-> MLflow

```