# SMRT Semantic Digital Twin

> **An LLM-powered semantic digital twin for industrial maintenance that transforms unstructured maintenance logs into a Neo4j Knowledge Graph, enabling explainable health analysis, interactive visualization, and natural-language querying through an AI Maintenance Assistant.**


![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![Neo4j](https://img.shields.io/badge/Neo4j-4581C3?logo=neo4j&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?logo=streamlit&logoColor=white)
![Ollama](https://img.shields.io/badge/Ollama-000000)
![Groq](https://img.shields.io/badge/Groq-F55036)
![Agno](https://img.shields.io/badge/Agno-blue)
---

## 🎥 Project Demo

> **Watch the complete project demonstration**

[▶️ Demo Video](docs/demo.mp4)

---

## Overview

Industrial maintenance teams generate large volumes of maintenance logs containing valuable operational knowledge. However, this information is typically stored as unstructured text, making it difficult to search, analyze, or use for maintenance planning.

This project addresses that challenge by building a **Semantic Digital Twin** that converts maintenance logs into structured knowledge using **local LLM inference**, models relationships inside a **Neo4j Knowledge Graph**, computes equipment health scores, and provides an intuitive dashboard alongside an AI-powered maintenance assistant for natural-language interaction.

Unlike conventional dashboards, the system preserves semantic relationships between maintenance events, equipment, components, and faults, enabling explainable analysis and graph-based reasoning.

---

## Core Capabilities

### 🤖 LLM Semantic Extraction

Transforms raw maintenance logs into structured maintenance events using **Llama 3** served locally through **Ollama**. The extracted entities and relationships are then post-processed and used to construct the Neo4j Knowledge Graph.


---

### 🕸 Neo4j Knowledge Graph

Builds a semantic knowledge graph representing relationships between equipment, maintenance logs, components, fault subtypes, and fault categories, enabling efficient graph traversal and explainable maintenance analysis.

---

### 📈 Health Scoring Engine

Computes dynamic equipment health scores by considering maintenance history, fault severity, repair recovery, and temporal degradation to model operational health over time.

---

### 📊 Semantic Digital Twin Dashboard

Provides an interactive Streamlit dashboard for exploring maintenance trends, monitoring equipment health, visualizing graph insights, and supporting maintenance decision-making.

---

### 💬 AI Maintenance Assistant

Supports natural-language querying over the digital twin through an AI assistant powered by **Agno**, **GPT-OSS (via Groq)**, and the **Neo4j Knowledge Graph**, allowing users to retrieve maintenance insights conversationally.

---

# System Workflow

The overall processing pipeline is illustrated below.

![System Workflow](docs/flow-diagram.png)

The pipeline begins with maintenance logs, performs semantic extraction using a locally hosted LLM, constructs a Neo4j knowledge graph, computes equipment health scores, and finally exposes the digital twin through an interactive dashboard and AI-powered maintenance assistant.

---

# Knowledge Graph Schema

![Knowledge Graph Schema]

```text
(:Car)
   |
   | HAS_LOG
   v
 (:Log)
   | \
   |  \ REPORTED_ISSUE
   |   \
AFFECTS  (:FaultSubtype) ---- IS_A ----> (:FaultCategory)
   |             ^
   v             |
(:Component) ---- HAS_FAULT
```

The semantic graph models relationships between railcars, maintenance logs, equipment components, detected fault subtypes, and fault categories. This graph-centric representation enables explainable maintenance reasoning, efficient graph traversal, and natural-language querying through the AI Maintenance Assistant.

---

# Application Preview

## Dashboard Overview

The Streamlit dashboard serves as the primary interface for monitoring equipment health, exploring maintenance history, and interacting with the semantic digital twin. It combines health indicators, operational insights, maintenance records, and digital twin visualizations into a unified interface.

| Dashboard Overview                           | Digital Twin View                      |
| -------------------------------------------- | -------------------------------------- |
| ![](docs/screenshots/dashboard-overview.png) | ![](docs/screenshots/digital-twin.png) |

---

## AI Maintenance Assistant

Natural-language assistant capable of answering maintenance-related questions using information stored within the Neo4j Knowledge Graph.

![AI Assistant](docs/screenshots/ai-maintenance-assistant.png)

---

## Neo4j Knowledge Graph

Interactive graph visualization demonstrating semantic relationships between maintenance entities and supporting graph-based exploration.

![Knowledge Graph](docs/screenshots/knowledge-graph.png)

---

## Analytics Dashboard

Visualization of maintenance statistics, health trends, and knowledge graph analytics used for maintenance monitoring and decision support.

![Analytics Dashboard](docs/screenshots/analytics-dashboard.png)

---

# Installation & Usage

## 1. Clone the repository

```bash
git clone https://github.com/Shivam2005-debug/SMRT-Semantic-Digital-Twin.git

cd SMRT-Semantic-Digital-Twin
```

---

## 2. Install dependencies

```bash
pip install -r requirements.txt
```

---

## 3. Configure environment variables

Create a `.env` file from `.env.example`.

```bash
cp .env.example .env
```

Populate the following values.

```env
GROQ_API_KEY=

NEO4J_URI=

NEO4J_USERNAME=

NEO4J_PASSWORD=
```

---

## 4. Building the Semantic Digital Twin Pipeline

The project follows a sequential processing pipeline that transforms raw maintenance logs into a Neo4j Knowledge Graph and generates the health simulation data required by the dashboard.

> **Prerequisite**
>
> The semantic extraction stage uses **Llama 3** running locally through **Ollama**. Before running the pipeline, ensure an Ollama server is running.
>
> The model is currently configured in `scripts/2_llm_extraction.py`:
>
> ```python
> MODEL_NAME = "llama3"
> ```
>
> To use another Ollama model (for example, `qwen2.5`, `gemma3`, etc.), simply update the `MODEL_NAME` variable before running the extraction script.

### Start Ollama

```bash
ollama serve
```

### Execute the pipeline

Run the following scripts in order:

```bash
python scripts/1_clean_data.py
python scripts/2_llm_extraction.py
python scripts/3_process_extraction.py
python scripts/4_build_graph.py
python scripts/5_simulation.py
```

This pipeline:

* Cleans and preprocesses the raw maintenance dataset.
* Performs semantic extraction using **Llama 3**.
* Post-processes the extracted entities and relationships.
* Builds the Neo4j Knowledge Graph.
* Generates the health simulation data required by the dashboard.

> **Note**
>
> Some generated artifacts (such as `health_simulation.json`) are **not included in this repository** because they exceed GitHub's file size limits. Running the pipeline above will regenerate all required artifacts.

---

## 5. Launching the Dashboard

After successfully completing the pipeline, start the Streamlit application:

```bash
streamlit run scripts/6_app.py
```

The dashboard requires:

* A running Neo4j database populated using `scripts/4_build_graph.py`.
* Generated project artifacts from the preprocessing pipeline (including `final_operational_data.csv` and `health_simulation.json`).
* A valid `.env` configuration.


---

# Future Improvements

* Incremental knowledge graph updates from newly added maintenance logs.
* Support for multiple industrial assets and equipment families.
* Integration with maintenance manuals using Retrieval-Augmented Generation (RAG).
* Cloud deployment with containerized services.

---

# Acknowledgements

This project was developed as part of an academic capstone exploring semantic digital twins, knowledge graphs, and LLM-powered maintenance intelligence for industrial equipment health monitoring.

