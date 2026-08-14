# AI Service Architecture

This document describes the internal architecture and processing flows of the FastAPI-based AI Microservice.

```mermaid
graph TD

    %% ==========================================
    %% Định nghĩa màu sắc các khối
    %% ==========================================
    classDef router fill:#FFEBEE,stroke:#C62828,stroke-width:2px,color:#000000,rx:8px,ry:8px;
    classDef node fill:#F3E5F5,stroke:#6A1B9A,stroke-width:2px,color:#000000,rx:8px,ry:8px;
    classDef tool fill:#E3F2FD,stroke:#1565C0,stroke-width:2px,color:#000000,rx:8px,ry:8px;
    classDef external fill:#FFF3E0,stroke:#EF6C00,stroke-width:2px,color:#000000,rx:8px,ry:8px;

    %% ==========================================
    %% AI Engine
    %% ==========================================
    subgraph AI_Engine ["FastAPI AI Microservice"]

        %% ==========================================
        %% API Routes
        %% ==========================================
        subgraph Endpoints ["API Routes"]

            IngestAPI["POST /ingest<br/>(Receive Document from NestJS)"]:::router

            ChatAPI["POST /ask<br/>(Receive Query from NestJS)"]:::router

        end

        %% ==========================================
        %% Data Ingestion Pipeline
        %% ==========================================
        subgraph Ingestion ["Data Ingestion Pipeline"]

            Parser["Document Parser<br/>(pypdf / pdf2image)"]:::tool

            Chunker["Semantic Chunker<br/>(Articles / Clauses)"]:::tool

            Embedder["Embedding Model<br/>(Text to Vector)"]:::tool

        end

        %% ==========================================
        %% LangGraph RAG Workflow
        %% ==========================================
        subgraph LangGraph ["LangGraph Agentic Workflow"]

            Guardrail["Intent Guard Node<br/>(Validate User Query)"]:::node

            Retriever["Retrieve Node<br/>(Hybrid Search)"]:::node

            Generator["Generate Node<br/>(Build Prompt + Call LLM)"]:::node

            Fallback["Fallback Node<br/>(No Relevant Legal Context)"]:::node

        end

    end

    %% ==========================================
    %% External Components
    %% ==========================================
    NEST_API[["NestJS Backend"]]:::external

    ES[("Elasticsearch<br/>(Hybrid Search)")]:::external

    PG[("PostgreSQL<br/>(Backup / Documents)")]:::external

    LLM(("OpenAI API<br/>(LLM)")):::external

    %% ==========================================
    %% Document Ingestion Flow
    %% ==========================================

    NEST_API -->|Upload Document| IngestAPI

    IngestAPI --> Parser

    Parser --> Chunker

    Chunker --> Embedder

    Embedder -->|Index Text & Vector| ES

    Embedder -->|Store Backup| PG

    %% ==========================================
    %% Chat / RAG Flow
    %% ==========================================

    NEST_API -->|Send User Query| ChatAPI

    ChatAPI --> Guardrail

    Guardrail -->|Valid Query| Retriever

    Guardrail -->|Out of Scope| Fallback

    Retriever -->|Hybrid Search / Retrieve Context| ES

    Retriever -->|Relevant Context| Generator

    Retriever -->|No Relevant Context| Fallback

    Generator -->|Prompt / Completion| LLM

    %% ==========================================
    %% Response Flow
    %% ==========================================

    Generator -->|Return JSON Response| ChatAPI

    Fallback -->|Return Fallback Response| ChatAPI

    ChatAPI -->|HTTP 200 Response| NEST_API

    %% ==========================================
    %% AI Engine Container Style
    %% ==========================================

    style AI_Engine fill:#FCF8FF,stroke:#CE93D8,stroke-width:2px,stroke-dasharray:5 5,color:#6A1B9A
```

## Architecture Overview

The AI Service is implemented as an independent **FastAPI microservice** responsible for document ingestion and AI-powered legal question answering.

### 1. API Routes

The service exposes two main endpoints:

- `POST /ingest`: Receives legal documents from the NestJS Backend and starts the document ingestion pipeline.
- `POST /ask`: Receives user queries from the NestJS Backend and starts the RAG workflow.

### 2. Data Ingestion Pipeline

The document ingestion pipeline processes uploaded legal documents through three main stages:

1. **Document Parser**: Extracts text from PDF documents.
2. **Semantic Chunker**: Splits legal documents into meaningful sections such as articles and clauses.
3. **Embedding Model**: Converts text chunks into vector representations.

The processed text and vectors are indexed in **Elasticsearch**, while PostgreSQL is used for backup/storage purposes.

### 3. LangGraph RAG Workflow

The `/ask` endpoint uses a LangGraph-based workflow consisting of:

- **Intent Guard Node**: Validates whether the user's question is relevant and within the intended scope.
- **Retrieve Node**: Performs hybrid search against Elasticsearch.
- **Generate Node**: Builds the prompt using retrieved context and sends it to the LLM.
- **Fallback Node**: Handles queries that are out of scope or have no relevant legal context.

### 4. External Components

The AI Service communicates with:

- **NestJS Backend** through HTTP APIs.
- **Elasticsearch** for hybrid text and vector search.
- **PostgreSQL** for document/backup storage.
- **OpenAI API** for LLM-based response generation.