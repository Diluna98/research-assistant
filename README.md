# Research Assistant and GPU Workload Agent

A local AI research assistant with agentic GPU workload monitoring,
inference benchmarking, and evidence based performance diagnostics.

The project combines a pretrained language model with tool calling,
research paper retrieval, GPU telemetry collection, and automated
performance evaluation.

It runs locally using Ollama and was developed and tested on an
NVIDIA GeForce RTX 4050 Laptop GPU.

https://github.com/user-attachments/assets/e0fe5046-d4fb-4827-b53b-18396410d212

## Overview

The system provides two main capabilities.

### 1. Research Paper Assistant

The research assistant allows users to query indexed research papers
using a locally running language model.

It supports:

* PDF document processing and text extraction
* Document chunking and indexing
* Hybrid retrieval combining BM25 keyword search and semantic embeddings using Reciprocal Rank Fusion (RRF)
* Evidence based question answering
* Page and chunk references

### 2. Agentic GPU Workload Diagnostics

The GPU agent can execute tools to inspect GPU activity, benchmark
language model inference, and investigate potential performance
regressions.

It supports:

* GPU utilization and memory monitoring
* GPU temperature and power measurements
* GPU clock frequency monitoring
* NVIDIA clock event decoding
* Automated inference benchmarking
* Performance baseline comparisons
* Regression detection
* Evidence based diagnostic analysis
* Diagnostic tool selection
* Structured logging
* Automated testing

## Hardware and Software

The project was developed using:

| Component | Configuration |
|-----------|---------------|
| Operating system | Windows 11 |
| GPU | NVIDIA GeForce RTX 4050 Laptop GPU |
| GPU memory | 6 GB |
| Language model | Qwen3 4B Instruct |
| Inference runtime | Ollama |
| Programming language | Python 3.14 |
| Containerization | Docker |
| Testing | pytest |
| Continuous integration | GitHub Actions |

## Design Principles

The implementation emphasizes:

1. Local model inference
2. Reproducible performance measurements
3. Separation of tool execution and diagnostic decision making
4. Evidence based analysis
5. Explicit handling of unavailable telemetry
6. Automated testing and reproducibility

The diagnostic system distinguishes observed GPU conditions from
possible explanations.

## Installation

### Prerequisites

The following software is required:

* Windows 11
* Python 3.14
* Ollama
* Git

An NVIDIA GPU is recommended for GPU workload benchmarking and
telemetry collection.

### 1. Clone the Repository

```powershell
git clone https://github.com/Diluna98/research-assistant.git
cd research-assistant
```

### 2. Create a Python Virtual Environment

```powershell
python -m venv .venv
```

Activate the environment:

```powershell
.\.venv\Scripts\Activate.ps1
```

### 3. Install Dependencies

```powershell
python -m pip install -e .
```

The project also includes `requirements-runtime.txt`, which provides
a smaller dependency set for its container environment.

### 4. Install the Language Models

Install Ollama and download the pretrained models:

```powershell
ollama pull qwen3:4b-instruct
ollama pull embeddinggemma:300m
```

The Qwen3 model performs language generation and tool selection.

EmbeddingGemma generates semantic embeddings for research paper
retrieval.

### 5. Configure Environment Variables

Copy the example configuration:

```powershell
Copy-Item .env.example .env
```

The default configuration is:

```dotenv
RA_MODEL=qwen3:4b-instruct
RA_OLLAMA_URL=http://127.0.0.1:11434
RA_TIMEOUT=180
```

The application reads these settings from the `.env` file.

### 6. Verify Ollama Connectivity

Ensure Ollama is running, then execute:

```powershell
Invoke-RestMethod http://127.0.0.1:11434/api/tags
```

The response should contain information about the installed models.

### 7. Run Automated Tests

```powershell
python -m pytest tests -v
```

The unit tests use simulated responses where appropriate and do not
require an NVIDIA GPU or a running Ollama server.

## Usage

### 1. Research Paper Assistant

Place a PDF document inside the `papers` directory:

```text
papers/
    MyResearchPaper.pdf
```

Currently, the application automatically selects a document when
exactly one PDF is present. If multiple PDFs are present, the user
must specify which document to index.

Start the assistant:

```powershell
python -m research_assistant.rag.rag_qa
```

Example question:

```text
what is this paper about?
```

The application automatically:

1. Discovers the PDF document.
2. Checks whether its document index is valid.
3. Extracts and chunks the PDF when necessary.
4. Validates the semantic embedding cache.
5. Generates embeddings when necessary.
6. Retrieves relevant passages using hybrid retrieval.
7. Generates an answer using the local Qwen3 model.

Document fingerprints are used to detect changes and prevent
outdated embedding caches from being reused.

Generated indexes and embeddings are stored locally in `results/`.

### 2. GPU Agent

Start the GPU agent:

```powershell
python -m research_assistant.agent.gpu_agent
```

Example requests:

```text
What is my current GPU utilization and temperature?
```

```text
Which applications are using my GPU?
```

```text
Run a Qwen3 inference benchmark.
```

```text
Diagnose my GPU workload performance.
```

The agent uses language model tool calling to select relevant
operations.

GPU measurements and performance statistics are obtained from
actual tool execution.

### 3. Inference Benchmarking

Run:

```powershell
python -m research_assistant.workloads.workload_benchmark
```

The benchmark performs model warmup followed by five measured
inference runs.

It collects generation speed, inference latency, and GPU telemetry.

When a saved baseline exists, the benchmark also compares current
performance against that baseline.

### 4. Docker

Build the production image:

```powershell
docker build --target production -t research-assistant:dev .
```

Run the research assistant using Windows PowerShell:

```powershell
docker run --rm -it `
  -e RA_OLLAMA_URL=http://host.docker.internal:11434 `
  --mount "type=bind,source=C:\home\research_assistant\papers,target=/app/papers,readonly" `
  --mount "type=bind,source=C:\home\research_assistant\results,target=/app/results" `
  research-assistant:dev
```

Ollama runs on the Windows host, while the research assistant runs
inside the Docker container.

Research papers and generated indexes are accessed through local
directory mounts. They are not included in the Docker image.

The production container runs the research paper assistant.
GPU telemetry and workload diagnostics are intended to run
directly on the Windows host.

### 5. Automated Tests

Run tests locally:

```powershell
python -m pytest tests -q
```

Or run the tests in Docker:

```powershell
docker build --target test -t research-assistant:test .
docker run --rm research-assistant:test
```

The automated tests use simulated external responses where
appropriate and do not require an active GPU workload.

## System Architecture

The project consists of two connected applications:

1. A research assistant for retrieving and analyzing scientific papers.
2. A GPU agent for executing workloads and investigating performance.

Both use a locally running Qwen3 language model through Ollama.

### Research Assistant Architecture

```mermaid
flowchart TD
    A["Research Question"] --> B["Document Preparation"]
    B --> C["PDF Index and Embedding Cache"]
    C --> D["Hybrid Retrieval"]
    D --> E["Relevant Evidence"]
    E --> F["Qwen3 via Ollama"]
    F --> G["Answer with Source References"]
```

The document preparation component checks document fingerprints
and regenerates outdated indexes.

Hybrid retrieval combines:

* BM25 keyword retrieval
* Semantic retrieval using EmbeddingGemma
* Reciprocal Rank Fusion to combine retrieval rankings

The retrieved passages provide the evidence used to generate answers.

### GPU Agent Architecture

```mermaid
flowchart TD
    A["User Request"] --> B["Qwen3 Tool Selection"]
    B --> C["Tool Dispatcher"]
    C --> D["GPU Telemetry"]
    C --> E["Research Retrieval"]
    C --> F["Workload Evaluation"]
    F --> G["Baseline Comparison"]
    G --> H{"Possible Regression?"}
    H -->|Yes| I["Evidence Analysis and Diagnostics"]
    H -->|No| J["Report Results"]
    I --> J
```

The language model interprets user requests and selects tools.

The application validates tool arguments before execution.

Performance measurements, regression comparisons, and diagnostic
decisions are implemented in Python.

This separates language model reasoning from deterministic
measurement and evaluation logic.

### Main Components

| Component | Responsibility |
|---|---|
| `rag_qa.py` | Research question answering |
| `index_paper.py` | PDF processing and document indexing |
| `document_fingerprint.py` | Document integrity fingerprints |
| `retrieve_semantic.py` | Semantic embedding generation and caching |
| `retrieve_hybrid.py` | BM25 and semantic retrieval fusion |
| `research_retrieval.py` | Research evidence retrieval interface |
| `gpu_agent.py` | Language model tool calling |
| `gpu_tool_dispatcher.py` | Tool validation and execution |
| `gpu_telemetry.py` | NVIDIA GPU measurements |
| `gpu_monitor.py` | Telemetry sampling during inference |
| `workload_runner.py` | Individual inference workload execution |
| `workload_benchmark.py` | Repeated inference benchmarking |
| `workload_regression.py` | Performance baseline comparison |
| `workload_diagnostics.py` | Regression investigation |
| `workload_analysis.py` | Interpretation of GPU evidence |
| `diagnostic_policy.py` | Diagnostic tool selection |
| `workload_report.py` | Deterministic diagnostic reporting |

## Experimental Results

### Agent Tool Selection Evaluation

We evaluated Qwen3 4B Instruct on its ability to select
appropriate tools for user requests.

The evaluation covers research retrieval, GPU telemetry,
process inspection, inference benchmarking, regression
diagnostics, multiple tool requests, and questions requiring
no tool execution.

Tool selection was evaluated using the agent's dry run mode.
The language model selected tools, but the tools themselves
were not executed.

A prediction was counted as correct only when the selected
tool names exactly matched the expected tool names,
regardless of their order.

| Evaluation | Correct | Accuracy |
|---|---:|---:|
| Initial development evaluation | 5/6 | 83.33% |
| Development evaluation after instruction refinement | 6/6 | 100.00% |
| Separate evaluation dataset | 12/12 | 100.00% |

The initial evaluation identified a failure to select the
research retrieval tool for a question about the indexed
paper.

After refining the system instructions, the agent correctly
selected the expected tools in all six development cases.

It subsequently achieved 12 correct selections on a separate
set of questions not used during instruction development.

These results indicate successful tool selection on the
evaluated questions.

However, the datasets are small. The results do not establish
general tool selection reliability or measure the factual
correctness of generated answers.

#### Reproducing the Evaluation

Development dataset:


```powershell
python evaluations/evaluate_tool_routing.py --cases evaluations/tool_routing_cases.json
```

Separate evaluation dataset:

```powershell
python evaluations/evaluate_tool_routing.py --cases evaluations/tool_routing_holdout.json
```

### Hardware

Experiments were performed locally using:

* NVIDIA GeForce RTX 4050 Laptop GPU
* 6 GB dedicated GPU memory
* Windows 11
* Ollama inference runtime
* Qwen3 4B Instruct

### Inference Performance

The benchmark uses a fixed inference workload with a maximum
generation length of 200 tokens.

The reported example consists of five measured runs after model
warmup.

| Metric | Measured Result |
|---|---|
| Average generation speed | 59.95 tokens/s |
| Speed standard deviation | 0.13 tokens/s |
| Average inference latency | 3.454 seconds |
| Average GPU utilization | 91.6% |
| Peak reported GPU memory usage | 4254 MiB |
| Maximum GPU temperature | 58°C |
| Average sampled GPU power | 67.2 W |
| Peak sampled GPU power | 69.0 W |
| Average GPU processing clock | 2609 MHz |

These results demonstrate local inference with simultaneous GPU
telemetry collection.

GPU memory and utilization measurements describe the reported
GPU state and are not isolated measurements of the language model
process alone.

### Performance Regression Evaluation

The workload evaluator compares current performance against a
previously recorded baseline.

For the example measurement:

| Metric | Comparison |
|---|---|
| Generation speed change | +1.68% |
| Inference latency change | -1.57% |
| Evaluation status | Within tolerance |

No performance regression was detected under the configured
tolerance.

This classification is an engineering threshold decision, not
a statistical demonstration of performance improvement.

### Diagnostic Evidence

The diagnostic system collects:

* GPU utilization
* GPU memory usage
* GPU temperature
* GPU power consumption
* GPU processing and memory clocks
* NVIDIA clock event indicators

Measurements are sampled during inference.

When a potential performance regression is detected, the system
analyzes the available evidence and selects relevant diagnostic
tools.

The diagnostic report distinguishes observed hardware conditions
from possible explanations.

## Limitations

The current implementation has several limitations:

1. The research assistant automatically selects a PDF only when
   exactly one PDF is present in the papers directory.

2. PDF extraction and language model interpretation may be
   imperfect, particularly for mathematical equations, tables,
   and complex document layouts.

3. Research answers depend on the quality of retrieved evidence.
   Source references do not independently guarantee factual
   correctness.

4. GPU telemetry describes sampled hardware conditions. It does
   not establish that a particular condition caused a measured
   performance change.

5. Benchmark results depend on the hardware, model configuration,
   background workloads, and operating conditions.

6. The Docker production image runs the research paper assistant.
   GPU telemetry and workload diagnostics are validated on the
   Windows host.

7. The implementation has been evaluated on a single local GPU.
   Performance results should not be generalized to other
   hardware without additional measurements.
