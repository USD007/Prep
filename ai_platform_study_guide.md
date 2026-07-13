# AI Platform / AI Engineer — Complete Concept Guide + Mock MCQs

> Built from your job description. Everything is explained **from the basics → what it is → what it does → how it works**, then tested with **practice MCQs** written in the same style as HackerEarth-type role assessments.

## How to use this guide

**About HackerEarth:** HackerEarth is an *assessment platform* companies use to build role-specific tests directly from a JD (like yours). The actual questions a company shows you are private and generated per-test, so no one can hand you "the real HackerEarth AI Engineer questions." What *is* reliable is (a) mastering the concept areas the JD names, and (b) practicing MCQs in the same format. This guide does both. The MCQs here are **original practice questions** modeled on those concept areas — use them for recall, not as leaked content.

**Structure (fundamentals first, then everything in the JD):**
1. Foundations — the AI core everything builds on
2. AI Systems & AgentOps
3. Cloud & Platform (GCP)
4. Containers, Kubernetes & Distributed Systems
5. Infrastructure & DevOps
6. Observability & Reliability (SRE)
7. Security & Enterprise
8. Highly-Desirable / Advanced topics
9. Resources + a study plan

Each part ends with a **Mock MCQ set** (answer + explanation right below each question).

---

# PART 1 — FOUNDATIONS (the AI core)

Everything else in this JD — RAG, agents, gateways, self-hosted inference — sits on top of these six ideas. Get these solid first.

## 1.1 Large Language Model (LLM)

**What it is.** A very large neural network trained to predict the next piece of text. "Large" refers to the number of learned parameters (weights) — billions to trillions.

**What it does.** Given some input text (a *prompt*), it produces likely continuation text. That single capability — next-token prediction — is enough to answer questions, write code, summarize, translate, and reason step by step.

**How it works (the chain you should be able to recite):**
- **Tokens** — text is broken into subword units called tokens (e.g. "engineering" → "engine" + "ering"). Models don't see characters or words, they see token IDs.
- **Transformer architecture** — the network uses *self-attention*, which lets every token look at (attend to) every other token to build context. This is why word order and long-range meaning are captured.
- **Parameters / weights** — the numbers learned during training. More parameters ≈ more capacity (and more cost to run).
- **Training** happens in stages: **pre-training** (predict the next token over a huge text corpus → general language ability), then **fine-tuning** and **RLHF** (Reinforcement Learning from Human Feedback) to make it follow instructions and behave helpfully/safely.
- **Inference** — actually running the trained model on your prompt to generate output.
- **Context window** — the maximum number of tokens the model can consider at once (prompt + output). Exceed it and older tokens get dropped/truncated.

**Why it matters for this role:** every platform decision (latency, cost, memory, routing) traces back to how tokens and the context window drive compute.

## 1.2 Embeddings (vector representations)

**What it is.** A way to turn text (or images, code, audio) into a list of numbers — a *vector* — that captures meaning.

**What it does.** Places similar meanings close together in a high-dimensional space. "dog" and "puppy" land near each other; "dog" and "invoice" land far apart. This makes *semantic* search possible (search by meaning, not exact keywords).

**How it works:**
- An **embedding model** maps input → a fixed-length vector (e.g. 768 or 1536 numbers).
- Similarity is measured geometrically — most commonly **cosine similarity** (angle between vectors). Closer angle = more similar meaning.
- The same model must embed both your documents and your queries, so they live in the same space.

## 1.3 Vector database

**What it is.** A database purpose-built to store embeddings and find the "nearest" ones to a query vector, fast, even across millions of vectors.

**What it does.** Answers "which stored items are most similar to *this*?" — the retrieval half of search and RAG.

**How it works:**
- Comparing a query against every stored vector (brute force) is too slow at scale, so vector DBs use **ANN (Approximate Nearest Neighbor)** indexes that trade a tiny bit of accuracy for huge speed.
- Common index types: **HNSW** (Hierarchical Navigable Small World — a graph you traverse) and **IVF** (inverted file — cluster then search relevant clusters).
- Core operations: **upsert** (insert/update vectors), **query** (top-k nearest), and **metadata filtering** (e.g. "nearest, but only docs from 2024").
- Examples named in your JD: **Pinecone, Qdrant, Weaviate, pgvector** (Postgres extension). pgvector is notable because it adds vectors to an existing SQL database instead of a separate system.

## 1.4 RAG — Retrieval-Augmented Generation

**What it is.** A pattern that gives an LLM *external, up-to-date, or private* knowledge at answer time by retrieving relevant text and putting it into the prompt.

**What it does.** Reduces hallucination and lets the model answer from your data (docs, wikis, tickets) without retraining the model.

**How it works — the pipeline (know this cold, it's a favorite MCQ topic):**
1. **Ingest** documents.
2. **Chunk** them into passages (chunking strategy matters — too big = noisy, too small = loses context).
3. **Embed** each chunk and **store** vectors + metadata in a vector DB. *(This is the offline/indexing phase.)*
4. At query time, **embed the user's question**.
5. **Retrieve** the top-k most similar chunks (ANN search).
6. Optionally **rerank** (a second, more precise model reorders results) and/or **rewrite the query**.
7. **Augment** the prompt: stuff the retrieved chunks in as context.
8. **Generate** the grounded answer with the LLM.

**Advanced variants worth naming:** *hybrid search* (combine keyword/BM25 + vector), *reranking*, *query expansion*, and *agentic RAG* (an agent decides what/when to retrieve).

## 1.5 AI inference & the inference pipeline

**What it is.** "Inference" = running a trained model to get outputs. The **inference pipeline** is the full path a request takes from arrival to response.

**What it does.** Turns a raw request into a returned answer, and is where you control latency, throughput, and cost.

**How it works:**
- **Tokenize** input → **model forward pass** → **decode** output tokens → detokenize → return.
- **Decoding/sampling strategies** control output style:
  - *Greedy* (always the most likely token — deterministic, can be repetitive).
  - *Temperature* (higher = more random/creative, lower = more focused).
  - *Top-k* (sample from the k most likely) and *Top-p / nucleus* (sample from the smallest set whose probability adds up to p).
- **Key performance levers** (these recur across the JD's "optimize latency/throughput/cost"): **batching**, **KV caching**, **quantization**, **speculative decoding** — all explained in Part 2.

## 1.6 AI agent (introduction)

**What it is.** An LLM-driven system that doesn't just answer once — it can **reason, plan, call tools, observe results, and loop** until a goal is met.

**What it does.** Handles multi-step tasks: "research X, call this API, check the result, then summarize" — deciding the steps itself rather than following a fixed script.

**How it works (the core loop):**
- **Think** (reason about what to do) → **Act** (call a tool / function) → **Observe** (read the result) → repeat.
- Building blocks: the **LLM** (the reasoner), **tools / function calling** (how it affects the world — search, DB queries, code execution), **memory** (short-term context + long-term store), and **planning** (breaking goals into steps).
- Contrast to remember: a plain LLM call is one-shot input→output; an agent is a *controller* that runs many calls and tool uses in a loop.

*(Agent architectures, multi-agent systems, and AgentOps are covered in depth in Part 2.)*

---

## ✅ Mock MCQ Set 1 — Foundations

**Q1.** In an LLM, what is a "token"?
- A) A single character of text
- B) A subword unit that the model actually processes
- C) An API authentication key
- D) One full sentence

**Answer: B.** Models operate on subword tokens (via a tokenizer), not raw characters, whole words, or sentences. (C confuses it with an auth token — a common distractor.)

---

**Q2.** The "context window" of an LLM refers to:
- A) The GPU memory available
- B) The maximum number of tokens (prompt + output) the model can attend to at once
- C) The time window before a request times out
- D) The number of parameters in the model

**Answer: B.** It's a token-length limit for what the model can consider in a single pass. A and D are about hardware/model size; C is a networking concept.

---

**Q3.** Two pieces of text with similar meaning will have embeddings that are:
- A) Identical bit-for-bit
- B) Close together in vector space (e.g. high cosine similarity)
- C) Always orthogonal
- D) Stored in the same database row

**Answer: B.** Semantic similarity maps to geometric closeness; identical vectors would require identical input, and orthogonal means *unrelated*.

---

**Q4.** Why do vector databases use ANN (Approximate Nearest Neighbor) indexes like HNSW instead of exact search?
- A) Exact search is impossible on vectors
- B) ANN trades a small amount of accuracy for large gains in search speed at scale
- C) ANN guarantees 100% correct results faster
- D) HNSW encrypts the vectors

**Answer: B.** Brute-force exact search is possible but too slow over millions of vectors; ANN accepts slight recall loss for major speedups. (C is wrong — it's *approximate*.)

---

**Q5.** In a RAG system, what is the primary purpose of retrieval?
- A) To fine-tune the LLM's weights on the fly
- B) To fetch relevant external context and inject it into the prompt so answers are grounded
- C) To compress the model
- D) To replace the LLM entirely

**Answer: B.** RAG grounds generation in retrieved context *without* changing model weights (that's what makes it cheaper/faster than fine-tuning for adding knowledge).

---

**Q6.** Put the RAG indexing (offline) steps in the correct order:
- A) Embed query → retrieve → chunk → store
- B) Chunk documents → embed chunks → store vectors in a vector DB
- C) Generate answer → embed → store
- D) Retrieve → rerank → chunk

**Answer: B.** Indexing is chunk → embed → store. Embedding the *query* and retrieving happen later, at query time.

---

**Q7.** Which decoding parameter most directly controls randomness/creativity of an LLM's output?
- A) Temperature
- B) Context window
- C) Parameter count
- D) Batch size

**Answer: A.** Higher temperature = more random sampling; lower = more focused/deterministic. The others don't govern sampling randomness.

---

**Q8.** What fundamentally distinguishes an "agent" from a single LLM call?
- A) An agent uses a bigger model
- B) An agent runs a reason → act (tool use) → observe loop, deciding its own steps
- C) An agent never uses tools
- D) An agent cannot use memory

**Answer: B.** The defining trait is the controller loop with tool use and dynamic step selection, not model size.

---

**Q9.** pgvector is best described as:
- A) A standalone managed vector database service
- B) An extension that adds vector similarity search to PostgreSQL
- C) A Python embedding model
- D) A Kubernetes operator

**Answer: B.** pgvector lets you store/query embeddings inside Postgres, avoiding a separate vector store for smaller-scale needs.

---

**Q10.** "Hybrid search" in retrieval typically combines:
- A) Two different LLMs
- B) Keyword (e.g. BM25) search with vector/semantic search
- C) Training and inference
- D) CPU and GPU inference

**Answer: B.** Hybrid search fuses lexical keyword matching with semantic vector matching to improve recall/precision.

---

# PART 2 — AI SYSTEMS & AgentOps

This is the core of the job: agent architectures, multi-agent systems, model gateways, self-hosted inference, and running all of it in production (AgentOps).

## 2.1 Agent architectures

**What it is.** The design pattern that structures how an agent reasons and acts.

**How it works — the main patterns:**
- **ReAct (Reason + Act).** The agent interleaves *thoughts* (reasoning traces) with *actions* (tool calls) and *observations*. Think → Act → Observe → Think… This is the workhorse pattern for tool-using agents.
- **Function / tool calling.** The model outputs a structured request ("call `get_weather(city="Paris")`"); your code runs the function and feeds the result back. Tools are how agents touch the real world.
- **Planning agents.** The agent first decomposes a goal into a plan (sub-tasks), then executes — better for complex, multi-step work.
- **Reflection / self-critique.** The agent reviews its own output and revises.

## 2.2 Workflows vs. agents (a key conceptual distinction)

**What it is.** Two ways to build LLM systems.
- **Workflows** = LLMs and tools orchestrated through **predefined code paths**. Deterministic, predictable, easier to test.
- **Agents** = the **LLM dynamically directs its own process** and tool use at runtime. More flexible, less predictable.

**What it does / how to choose.** Use **workflows** when the steps are known and you want reliability and low cost; use **agents** when the path can't be pre-scripted and you need model-driven flexibility. Many production systems are mostly workflows with agentic steps where needed. Common workflow patterns: **prompt chaining** (output of one step feeds the next), **routing** (classify input, send to the right handler), **parallelization** (run steps concurrently), **orchestrator-workers** (a lead model delegates subtasks), **evaluator-optimizer** (one model generates, another critiques in a loop).

## 2.3 Multi-agent systems

**What it is.** Several specialized agents cooperating on a task.

**How it works — patterns:**
- **Supervisor / orchestrator-worker.** A lead agent routes subtasks to worker agents and combines results.
- **Hierarchical.** Agents arranged in tiers (manager → team leads → workers).
- **Sequential / pipeline.** Output of one agent is input to the next.
- **Debate / collaboration.** Agents propose and critique to converge on an answer.

**Trade-off:** more agents = more capability but more latency, cost, and coordination complexity — a realistic scenario-question theme.

## 2.4 Model orchestration patterns

**What it is.** Coordinating multiple models or steps into one flow.

**How it works:** **chaining** (sequential steps), **routing** (send the request to the best model for the job), **ensembling** (combine multiple models' outputs), **fallback** (if model A fails/timeouts, try model B). Orchestration is about *reliability and quality*, not just wiring.

## 2.5 Model Gateway / LLM router

**What it is.** A **proxy layer that sits in front of many LLM providers** (OpenAI, Azure OpenAI, Claude/Anthropic, Gemini, plus self-hosted models) and exposes **one unified API**.

**What it does (why every AI platform builds one):**
- **Unified interface** — one API for all providers; swap models without changing app code.
- **Routing** — pick a model by cost, latency, capability, or availability.
- **Load balancing & fallback** — spread traffic; auto-retry on another provider if one fails or is rate-limited.
- **Rate limiting & quotas** — protect budgets and providers.
- **Caching** — return cached responses for repeated prompts to cut cost/latency.
- **Key management & security** — centralize provider API keys; enforce guardrails.
- **Observability** — one place for logs, token usage, and cost tracking.

**How it works.** Requests hit the gateway → it authenticates, applies policy (routing/limits/cache) → forwards to the chosen provider in that provider's format → normalizes the response back. Examples: **LiteLLM, Portkey, Kong AI Gateway**, and cloud-native gateways. This maps directly to the JD's "Build and operate Model Gateways and LLM routing layers across providers."

## 2.6 Self-hosted inference (serving your own models)

**What it is.** Running open models on your own GPUs instead of calling a hosted API — for cost control, privacy, or customization.

**How it works — the serving stack in your JD:**
- **vLLM** — high-throughput LLM server. Its signature feature is **PagedAttention**, which manages the KV cache like OS paging so GPU memory isn't wasted, plus **continuous batching**. Best-in-class throughput for many workloads.
- **TGI (Text Generation Inference)** — Hugging Face's production serving stack (batching, streaming, tensor parallelism).
- **Ollama** — the easy, developer-friendly way to run models locally (pulls quantized GGUF models with one command). Great for dev/prototyping, not high-scale serving.
- **Ray Serve** — a scalable *serving framework* (on Ray) for composing and autoscaling model deployments across a cluster.
- *(Also common: TensorRT-LLM for NVIDIA-optimized inference.)*

## 2.7 Optimizing latency, throughput, and cost

**What it is.** The techniques that make inference fast and cheap — a JD responsibility and a rich MCQ area.

**How each works:**
- **KV cache.** During generation, attention keys/values for previous tokens are cached so they aren't recomputed every step → big speedup for long outputs.
- **Batching.**
  - *Static batching* waits to fill a batch (idle GPU if requests trickle in).
  - *Continuous (in-flight) batching* adds/removes requests as they finish, keeping the GPU busy → far better utilization. This is why vLLM/TGI are fast.
- **Quantization.** Store weights at lower precision (FP16 → INT8/INT4) to cut memory and speed up inference, with a small accuracy trade-off. Methods: **GPTQ, AWQ, GGUF**.
- **Speculative decoding.** A small "draft" model proposes several tokens; the big model verifies them in one pass → fewer expensive steps.
- **Distinction to keep straight:** **latency** = time for one request (user-felt speed); **throughput** = requests/tokens per second across all users (capacity/cost efficiency). Batching *raises throughput* but can *add latency* — a classic trade-off question.

## 2.8 AgentOps

**What it is.** The operational discipline — think **DevOps/MLOps for AI agents** — for deploying, monitoring, evaluating, versioning, and governing agents in production.

**What it does / how it works:** provides **tracing** (record every step, tool call, and token of an agent run), **evaluation** (measure quality/accuracy, catch regressions), **cost & token tracking**, **guardrails** (safety/PII/policy checks), **prompt & version management**, and **observability/alerting**. Tools you'll hear: **LangSmith, Langfuse, Arize Phoenix**. This backs the JD's "Drive the evolution of AgentOps frameworks for managing AI agents at scale."

---

## ✅ Mock MCQ Set 2 — AI Systems & AgentOps

**Q11.** In the ReAct pattern, an agent interleaves:
- A) Training and evaluation
- B) Reasoning (thoughts), actions (tool calls), and observations
- C) Two LLMs debating
- D) Encryption and decryption

**Answer: B.** ReAct = Reason + Act: think, take an action/tool call, observe the result, repeat.

---

**Q12.** According to the common workflow-vs-agent distinction, a *workflow* is:
- A) An LLM freely deciding its own steps at runtime
- B) LLMs/tools orchestrated through predefined code paths
- C) A multi-agent debate
- D) A fine-tuning job

**Answer: B.** Workflows use predetermined paths (predictable); agents let the model dynamically direct the process.

---

**Q13.** The primary purpose of a Model Gateway / LLM router is to:
- A) Train new models
- B) Provide a unified API in front of multiple providers with routing, fallback, caching, and cost/rate controls
- C) Store embeddings for RAG
- D) Replace Kubernetes

**Answer: B.** It's a proxy that abstracts many LLM providers behind one interface and adds routing, fallback, caching, limits, and observability.

---

**Q14.** vLLM is known for which technique that improves GPU memory efficiency for the KV cache?
- A) PagedAttention
- B) Gradient descent
- C) TLS termination
- D) Blue-green deployment

**Answer: A.** PagedAttention manages KV-cache memory like OS paging, reducing waste and boosting throughput.

---

**Q15.** Which tool is best suited for *easily running LLMs locally during development*, rather than high-scale production serving?
- A) vLLM
- B) TGI
- C) Ollama
- D) Ray Serve

**Answer: C.** Ollama is the developer-friendly local runner; vLLM/TGI/Ray Serve target production/scale.

---

**Q16.** Continuous (in-flight) batching improves throughput because it:
- A) Waits until a full batch is collected before running
- B) Adds and removes requests from the running batch as they complete, keeping the GPU utilized
- C) Runs each request on a separate GPU
- D) Disables the KV cache

**Answer: B.** Unlike static batching (which idles waiting to fill a batch), continuous batching keeps the GPU busy by swapping requests in/out dynamically.

---

**Q17.** Quantizing a model from FP16 to INT4 primarily aims to:
- A) Increase accuracy with no downsides
- B) Reduce memory footprint and speed up inference, with a small accuracy trade-off
- C) Encrypt the weights
- D) Increase the context window

**Answer: B.** Lower precision shrinks memory and speeds inference; the trade-off is a potential small accuracy drop.

---

**Q18.** A team reports each individual response is fast but the system can't handle many concurrent users cheaply. Which metric are they struggling with?
- A) Latency
- B) Throughput
- C) Context window
- D) Temperature

**Answer: B.** Per-request speed = latency (fine here); handling many requests/sec efficiently = throughput (the problem).

---

**Q19.** "AgentOps" most closely means:
- A) A specific vector database
- B) DevOps/MLOps practices and tooling for deploying, tracing, evaluating, and governing AI agents in production
- C) A decoding strategy
- D) A GCP service

**Answer: B.** It's the operational layer — tracing, eval, cost tracking, guardrails, versioning — for agents at scale.

---

**Q20.** In an orchestrator-workers pattern, the orchestrator's job is to:
- A) Run all subtasks itself sequentially
- B) Decompose the task and delegate subtasks to worker agents/models, then combine results
- C) Quantize the model
- D) Serve the vector index

**Answer: B.** The lead/orchestrator delegates to workers and synthesizes their outputs — trading coordination overhead for parallel specialization.

---

# PART 3 — CLOUD & PLATFORM (GCP)

The JD is GCP-primary. Start with cloud fundamentals, then the specific GCP services named.

## 3.1 Cloud computing fundamentals

**What it is.** Renting compute, storage, and networking on demand instead of owning servers.

**How it works — the service models:**
- **IaaS (Infrastructure as a Service)** — you rent raw building blocks (VMs, disks, networks). Most control, most management. *(GCP: Compute Engine.)*
- **PaaS (Platform as a Service)** — you deploy code/containers; the platform manages servers, scaling, patching. *(GCP: Cloud Run, App Engine.)*
- **SaaS (Software as a Service)** — finished software you just use (Gmail, Salesforce).
- **Serverless** — you run code/containers without managing servers; often *scales to zero* and bills per use.

**Key geography terms:**
- **Region** — a geographic area (e.g. `us-central1`).
- **Zone** — an isolated location *within* a region. Spreading across zones = high availability (a zone can fail without taking you down).

## 3.2 Core GCP services in the JD

**GKE (Google Kubernetes Engine)** — *managed Kubernetes*. Google runs the control plane; you run workloads. Modes: **Standard** (you manage node pools) and **Autopilot** (Google manages nodes, you pay per pod). This is the JD's primary platform.

**Cloud Run** — *serverless containers*. Deploy a container, it scales automatically **including to zero**, and you pay per request/compute time. Great for stateless services and APIs where you don't want to manage a cluster.

**BigQuery** — *serverless data warehouse*. Run SQL analytics over huge datasets; **columnar** storage and separation of storage/compute make it fast and scalable. Used for analytics, not transactional apps.

**Pub/Sub** — *managed messaging* (publish/subscribe). Publishers send messages to a **topic**; subscribers read via a **subscription**. It **decouples** producers from consumers, absorbs spikes, and enables event-driven and async pipelines. Delivery is **at-least-once** (so consumers should be idempotent).

**IAM (Identity and Access Management)** — controls **who (principal) can do what (role) on which resource**. Follow **least privilege**. Core pieces: *principals* (users, groups, service accounts), *roles* (bundles of permissions), *policies* (bindings of principals→roles on a resource).

**VPC (Virtual Private Cloud)** — your software-defined private network in the cloud: **subnets**, **firewall rules**, routes, and private connectivity. It isolates and secures how resources talk to each other and the internet.

**Cloud Monitoring** (with Cloud Logging; formerly Stackdriver) — collects **metrics, dashboards, and alerts** (and logs) for GCP resources. This is the GCP-native observability stack referenced in the JD.

---

## ✅ Mock MCQ Set 3 — Cloud & GCP

**Q21.** Which GCP service is *managed Kubernetes*?
- A) Cloud Run
- B) GKE
- C) BigQuery
- D) Pub/Sub

**Answer: B.** GKE = Google Kubernetes Engine (managed K8s). Cloud Run is serverless containers, not a full cluster.

---

**Q22.** A key feature of Cloud Run that GKE Standard does *not* give you by default is:
- A) Running containers
- B) Automatic scale-to-zero with per-request billing and no cluster to manage
- C) Using IAM
- D) Networking

**Answer: B.** Cloud Run is serverless: it scales to zero and you don't manage nodes; GKE Standard keeps nodes running and requires cluster management.

---

**Q23.** BigQuery is best described as a:
- A) Transactional (OLTP) database for high-frequency writes
- B) Serverless, columnar data warehouse for large-scale SQL analytics (OLAP)
- C) Message broker
- D) Container registry

**Answer: B.** BigQuery targets analytics over huge datasets (OLAP), not transactional workloads.

---

**Q24.** In Pub/Sub, publishers send messages to a ___ and subscribers receive them via a ___:
- A) subscription / topic
- B) topic / subscription
- C) queue / stream
- D) bucket / object

**Answer: B.** Publishers → **topic**; subscribers consume via a **subscription**. This decoupling enables async, event-driven design.

---

**Q25.** Pub/Sub's default delivery guarantee is at-least-once, which means consumers should be:
- A) Stateful
- B) Idempotent (safe to process the same message more than once)
- C) Single-threaded
- D) Written in Go

**Answer: B.** At-least-once can deliver duplicates, so processing must be idempotent to avoid double effects.

---

**Q26.** IAM fundamentally answers which question?
- A) How fast is my model?
- B) Who (principal) can perform what action (role) on which resource?
- C) Which region should I deploy to?
- D) How many pods are running?

**Answer: B.** IAM = identity + authorization: principal → role → resource, ideally with least privilege.

---

**Q27.** A VPC primarily provides:
- A) A managed SQL database
- B) A software-defined private network (subnets, firewall rules, routing) to isolate and secure resources
- C) A CI/CD pipeline
- D) An LLM gateway

**Answer: B.** VPC is your isolated cloud network with subnets and firewall controls.

---

**Q28.** Spreading a workload across multiple *zones* within a region primarily improves:
- A) Model accuracy
- B) High availability / fault tolerance (surviving a single zone failure)
- C) Token throughput
- D) Code readability

**Answer: B.** Zones are isolated failure domains inside a region; multi-zone deployment survives a zone outage.

---

**Q29.** Deploying code without managing servers, often scaling to zero and billing per use, describes:
- A) IaaS
- B) Serverless / PaaS
- C) On-premises
- D) A monolith

**Answer: B.** That's the serverless/PaaS model (e.g. Cloud Run); IaaS means you still manage VMs.

---

**Q30.** Which pairing is correct?
- A) Compute Engine = SaaS
- B) Cloud Run = IaaS
- C) Compute Engine = IaaS (VMs), Cloud Run = serverless/PaaS
- D) BigQuery = message broker

**Answer: C.** Compute Engine gives raw VMs (IaaS); Cloud Run is serverless containers (PaaS-style).

---

# PART 4 — CONTAINERS, KUBERNETES & DISTRIBUTED SYSTEMS

The JD wants "deep production experience with Kubernetes." Build from containers → Kubernetes objects → scaling/HA → distributed-systems theory → event-driven architecture.

## 4.1 Containers & Docker

**What it is.** A container packages an application **plus all its dependencies** into a single portable image that runs the same everywhere.

**What it does.** Solves "works on my machine" — the same image runs on a laptop, a CI runner, or a cluster.

**How it works:**
- A container uses **OS-level virtualization** — it shares the host kernel but is isolated via Linux **namespaces** (isolation) and **cgroups** (resource limits). This makes it **much lighter than a VM** (no full guest OS).
- **Image** = the read-only blueprint (built from a `Dockerfile`); **container** = a running instance of an image.
- Images are stored in a **registry** (Docker Hub, Artifact Registry) and pulled to run.

## 4.2 Kubernetes fundamentals

**What it is.** An open-source **container orchestrator** — it schedules, scales, heals, and networks containers across a fleet of machines.

**What it does.** You declare the desired state ("run 3 replicas of this app"); Kubernetes continuously makes reality match it (self-healing, rolling updates, scaling).

**How it works — architecture:**
- **Control plane** (the brain): **API server** (front door), **etcd** (key-value store of cluster state), **scheduler** (places pods on nodes), **controller manager** (drives desired state).
- **Nodes** (workers): run **kubelet** (agent that runs pods) and **kube-proxy** (networking).

**Core objects (know these — the densest MCQ zone):**
- **Pod** — smallest deployable unit; one or more containers sharing network/storage. Pods are ephemeral.
- **ReplicaSet** — keeps a specified number of pod replicas running.
- **Deployment** — manages ReplicaSets for **stateless** apps; enables **rolling updates** and rollbacks. *(Most common object you'll create.)*
- **StatefulSet** — for **stateful** apps needing stable identity/storage and ordered startup (databases, etc.).
- **DaemonSet** — runs one pod **per node** (agents like log collectors).
- **Job / CronJob** — run-to-completion and scheduled tasks.
- **Service** — a **stable network endpoint** for a set of pods (pods come and go, the Service IP/DNS stays):
  - *ClusterIP* (internal only, default), *NodePort* (opens a port on every node), *LoadBalancer* (external cloud LB).
- **Ingress** — HTTP(S) routing/host-path rules to route external traffic to Services.
- **ConfigMap** — non-secret configuration; **Secret** — sensitive data (base64-encoded, should be access-controlled/encrypted).
- **Namespace** — a virtual partition of the cluster for isolation/organization.
- **Probes** — **liveness** (restart if unhealthy), **readiness** (only send traffic when ready), **startup** (for slow starters).

## 4.3 Autoscaling, networking, storage, HA

**Autoscaling (three distinct autoscalers — a classic "which one" question):**
- **HPA (Horizontal Pod Autoscaler)** — adds/removes **pod replicas** based on metrics (CPU, memory, or custom).
- **VPA (Vertical Pod Autoscaler)** — adjusts a pod's **resource requests/limits** (sizes pods up/down).
- **Cluster Autoscaler** — adds/removes **nodes** when pods can't be scheduled or nodes are underused.
- *(KEDA — event-driven autoscaling from queue depth, Kafka lag, etc.; can scale to zero.)*

**Networking:** each pod gets its own IP; Services provide stable addressing/load balancing; **NetworkPolicies** restrict pod-to-pod traffic (a security control).

**Storage:** **PersistentVolume (PV)** = a piece of storage; **PersistentVolumeClaim (PVC)** = a pod's request for storage; **StorageClass** = dynamic provisioning template. Needed because pods are ephemeral but data must persist.

**High availability:** run **multiple replicas across zones**, use **health probes**, set **PodDisruptionBudgets** (limit how many pods go down during maintenance), and use anti-affinity to spread pods.

## 4.4 Distributed systems concepts

**What it is.** Systems where components run on multiple machines and coordinate over a network.

**Key ideas (favorite theory MCQs):**
- **CAP theorem** — during a **network Partition**, a system must choose between **Consistency** and **Availability** (you can't have both while partitioned; partition tolerance is mandatory in practice). So real systems are effectively **CP** or **AP**.
- **Consistency models** — *strong* (everyone sees the latest write immediately) vs *eventual* (replicas converge over time).
- **Consensus** — algorithms like **Raft** and **Paxos** let nodes agree on a value despite failures (etcd uses Raft).
- **Idempotency** — an operation that can be applied multiple times with the same result; essential when retries can duplicate requests.
- **Retries + exponential backoff** — retry failed calls with increasing delays (+ jitter) to avoid overwhelming a struggling service.
- **Load balancing** — distribute requests across instances.

## 4.5 Event-driven architecture (EDA)

**What it is.** A design where services communicate by **emitting and reacting to events** (asynchronous messages) rather than calling each other directly.

**What it does.** **Decouples** producers from consumers → independent scaling, resilience (a down consumer doesn't block producers), and buffering of spikes.

**How it works:**
- An **event broker/queue** (Pub/Sub, **Kafka**, RabbitMQ) sits between producers and consumers.
- **Pub/Sub pattern** — publishers emit to topics; many subscribers react.
- **Event sourcing** — store state as a log of events (rebuild state by replaying).
- **CQRS** — separate the write model from the read model.
- Contrast: **synchronous** (request waits for a reply) vs **asynchronous/event-driven** (fire-and-forget, react later).

---

## ✅ Mock MCQ Set 4 — Containers, Kubernetes & Distributed Systems

**Q31.** How do containers differ from virtual machines?
- A) Containers include a full guest OS; VMs don't
- B) Containers share the host kernel (isolated via namespaces/cgroups) and are lighter than VMs
- C) Containers cannot be isolated
- D) There is no difference

**Answer: B.** Containers virtualize at the OS level (shared kernel), making them lighter/faster than VMs, which each run a full guest OS.

---

**Q32.** What is the smallest deployable unit in Kubernetes?
- A) Container
- B) Pod
- C) Node
- D) Deployment

**Answer: B.** The **Pod** (one or more containers sharing network/storage) is the smallest deployable unit; you don't deploy bare containers.

---

**Q33.** Which object manages ReplicaSets and provides rolling updates for a *stateless* app?
- A) StatefulSet
- B) DaemonSet
- C) Deployment
- D) Job

**Answer: C.** Deployments manage ReplicaSets and handle rolling updates/rollbacks for stateless workloads.

---

**Q34.** You need each node to run exactly one copy of a log-collector pod. Use a:
- A) Deployment
- B) StatefulSet
- C) DaemonSet
- D) CronJob

**Answer: C.** A DaemonSet ensures one pod per node — ideal for node-level agents like log/metric collectors.

---

**Q35.** A Kubernetes **Service** exists primarily to:
- A) Store persistent data
- B) Provide a stable network endpoint/load balancing for a changing set of pods
- C) Build container images
- D) Schedule cron tasks

**Answer: B.** Pods are ephemeral with changing IPs; a Service gives a stable IP/DNS and load-balances across matching pods.

---

**Q36.** The **Horizontal Pod Autoscaler (HPA)** scales by:
- A) Adding/removing nodes
- B) Changing a pod's CPU/memory requests
- C) Adding/removing pod replicas based on metrics
- D) Restarting unhealthy containers

**Answer: C.** HPA changes the **replica count**. Node scaling = Cluster Autoscaler; resizing pod resources = VPA; restarts = liveness probes.

---

**Q37.** Pods can't be scheduled because the cluster is out of capacity. Which component adds more nodes?
- A) HPA
- B) VPA
- C) Cluster Autoscaler
- D) Ingress

**Answer: C.** The Cluster Autoscaler provisions/removes **nodes** based on scheduling pressure.

---

**Q38.** A **readiness probe** is used to:
- A) Restart a container that has crashed
- B) Decide when a pod is ready to receive traffic
- C) Autoscale the cluster
- D) Encrypt secrets

**Answer: B.** Readiness controls traffic routing (only send requests when ready); **liveness** handles restarts.

---

**Q39.** Per the CAP theorem, during a network partition a distributed system must trade off between:
- A) Consistency and Availability
- B) Latency and Throughput
- C) CPU and Memory
- D) Read and Write speed

**Answer: A.** With partitions unavoidable, you choose Consistency **or** Availability during a partition (CP vs AP).

---

**Q40.** Why should operations be **idempotent** in distributed systems?
- A) To make them run faster
- B) So that retries/duplicate deliveries don't cause incorrect repeated effects
- C) To reduce storage
- D) To improve model accuracy

**Answer: B.** Retries and at-least-once delivery can duplicate requests; idempotency makes repeated application safe.

---

**Q41.** Which best describes the benefit of an **event-driven architecture**?
- A) It forces all calls to be synchronous
- B) It decouples producers and consumers via a broker, enabling independent scaling and resilience
- C) It removes the need for any messaging system
- D) It guarantees strong consistency everywhere

**Answer: B.** A broker between producers/consumers decouples them, so components scale and fail independently.

---

**Q42.** A **PersistentVolumeClaim (PVC)** is:
- A) The physical disk itself
- B) A pod's request for storage, which binds to a PersistentVolume
- C) A networking rule
- D) A scaling policy

**Answer: B.** The PVC is the *request*; it binds to a PV (the actual storage), often provisioned via a StorageClass.

---

# PART 5 — INFRASTRUCTURE & DevOps

Terraform/IaC, CI/CD, and GitOps — how the platform gets built and shipped repeatably.

## 5.1 Infrastructure as Code (IaC) & Terraform

**What it is.** Managing infrastructure (networks, clusters, databases) through **code and config files** instead of clicking in a console.

**What it does.** Makes infra **versioned, reviewable, repeatable, and automatable** — the same code produces the same environment every time, and changes go through pull requests.

**How Terraform works (the specifics that get tested):**
- **Declarative** — you describe the *desired end state* in **HCL** (HashiCorp Configuration Language); Terraform figures out the steps to get there. (Contrast: *imperative* = you script each step.)
- **Providers** — plugins that talk to a platform's API (Google, AWS, Kubernetes, etc.).
- **Resources** — the things you declare (a VM, a GKE cluster, a bucket).
- **State file** — Terraform records what it has created in a **state** file so it knows the mapping between your code and real infrastructure. State is typically stored **remotely** (e.g. a GCS bucket) with **locking** so teammates don't clobber each other.
- **Workflow:** `init` (set up providers) → `plan` (preview changes) → `apply` (make them) → `destroy` (tear down). **Plan before apply** is the golden rule.
- **Modules** — reusable, parameterized bundles of resources (DRY infrastructure).
- **Idempotent** — re-running with no code change makes no changes; Terraform detects **drift** (manual changes that differ from code).

## 5.2 CI/CD

**What it is.** Automation for integrating, testing, and shipping code.
- **CI (Continuous Integration)** — on every commit, automatically **build and run tests** so problems are caught early and code stays integrable.
- **CD (Continuous Delivery)** — every passing build is **automatically prepared for release** (deployable at the click of a button).
- **CD (Continuous Deployment)** — one step further: every passing change **auto-deploys to production** with no manual gate.

**How it works:** a **pipeline** defines stages (build → test → scan → deploy) triggered by events (push, PR, tag). Tools: **GitHub Actions, GitLab CI, Jenkins, Google Cloud Build**.

**Deployment strategies (common scenario questions):**
- **Rolling** — replace instances gradually.
- **Blue-green** — run two full environments (blue=current, green=new), switch traffic over, roll back instantly by switching back.
- **Canary** — release to a small % of users first, watch metrics, then expand.

## 5.3 GitOps (ArgoCD, Flux)

**What it is.** An operating model where **Git is the single source of truth** for declarative infrastructure and application state, and an in-cluster agent **continuously reconciles** the live system to match Git.

**What it does.** You change infra/apps by **committing to Git** (a PR); the agent detects the diff and applies it. This gives auditability (Git history), easy rollback (revert a commit), and automatic **drift correction**.

**How it works:**
- **Declarative desired state** lives in a Git repo (e.g. Kubernetes manifests, Helm charts).
- An **agent in the cluster** — **ArgoCD** or **Flux** — watches the repo and the cluster, and **reconciles** (makes cluster = Git). This is **pull-based** (the cluster pulls changes), considered more secure than pushing credentials into the cluster from CI.
- Contrast with traditional CI-push deploys, where a pipeline pushes changes into the cluster.

---

## ✅ Mock MCQ Set 5 — Infrastructure & DevOps

**Q43.** Terraform is a ___ tool, meaning you declare the desired end state rather than scripting each step:
- A) imperative
- B) declarative
- C) procedural
- D) object-oriented

**Answer: B.** Terraform is declarative (HCL describes the target state); it computes the actions needed to reach it.

---

**Q44.** What is the purpose of the Terraform **state** file?
- A) To store application logs
- B) To track the mapping between your configuration and the real infrastructure it manages
- C) To hold container images
- D) To define autoscaling rules

**Answer: B.** State records what Terraform created so it can plan diffs and detect drift; it's usually stored remotely with locking.

---

**Q45.** The recommended Terraform workflow is:
- A) apply → plan → init
- B) init → plan → apply
- C) destroy → apply → plan
- D) plan → destroy → init

**Answer: B.** Initialize providers, **plan** (preview), then **apply**. Reviewing the plan before apply is best practice.

---

**Q46.** In Continuous Integration (CI), the main goal is to:
- A) Deploy straight to production without tests
- B) Automatically build and test code on each commit to catch issues early
- C) Provision cloud networks
- D) Manage secrets

**Answer: B.** CI = frequent automated build+test so integration problems surface immediately.

---

**Q47.** A **canary deployment** works by:
- A) Replacing all instances at once
- B) Releasing to a small subset of users first, monitoring, then rolling out further
- C) Running two identical full environments and switching traffic
- D) Never deploying to production

**Answer: B.** Canary limits blast radius by exposing a small percentage first. (Two full environments with a switch = blue-green.)

---

**Q48.** In GitOps, the single source of truth for the desired system state is:
- A) A wiki page
- B) A Git repository
- C) The cluster's live state
- D) A spreadsheet

**Answer: B.** Git holds declarative desired state; an agent reconciles the cluster to match it.

---

**Q49.** ArgoCD and Flux are best described as:
- A) Vector databases
- B) GitOps controllers that continuously reconcile cluster state to match a Git repo
- C) Container runtimes
- D) LLM serving engines

**Answer: B.** They are GitOps agents that pull desired state from Git and apply it to the cluster.

---

**Q50.** A benefit of GitOps' pull-based model over pushing from CI is:
- A) It's slower
- B) The cluster pulls changes, so you don't hand cluster credentials to external CI systems (more secure + auditable)
- C) It removes the need for Git
- D) It disables rollbacks

**Answer: B.** Pull-based reconciliation avoids exposing cluster credentials to CI and gives Git-based audit/rollback.

---

**Q51.** "Drift" in infrastructure terms means:
- A) Network latency increasing over time
- B) The real infrastructure differing from what's declared in code
- C) A model losing accuracy
- D) Slow disk I/O

**Answer: B.** Drift is when live infra diverges from the declared state (e.g. a manual console change); IaC/GitOps tools detect and correct it.

---

**Q52.** Terraform **modules** primarily provide:
- A) Encryption at rest
- B) Reusable, parameterized groups of resources (DRY, consistent infra)
- C) Real-time monitoring
- D) Autoscaling

**Answer: B.** Modules package resources for reuse across environments/teams, avoiding copy-paste infrastructure.

---

# PART 6 — OBSERVABILITY & RELIABILITY (SRE)

The JD asks you to "define and implement SRE practices" and build observability with Prometheus/Grafana/OTEL/ELK.

## 6.1 Observability — the three pillars

**What it is.** Observability is the ability to understand a system's internal state from its outputs — so you can debug problems you didn't anticipate. It rests on **three pillars**:

- **Metrics** — numeric time-series (CPU %, request rate, error rate, latency). Cheap to store, great for dashboards and alerts.
  - **Prometheus** — the standard metrics system. It **pulls (scrapes)** metrics from targets and stores them as time-series; you query with **PromQL**.
- **Logs** — timestamped discrete event records (text). Best for detailed, after-the-fact investigation.
  - **ELK stack** — **E**lasticsearch (store/search), **L**ogstash (ingest/transform), **K**ibana (visualize). (Loki is a lighter alternative.)
- **Traces** — follow a single request as it hops **across services** (distributed tracing), showing where time is spent. Essential in microservices.
  - **Jaeger** / **Tempo** store and visualize traces.

**Glue:**
- **Grafana** — the visualization/dashboard layer that sits on top of metrics, logs, and traces (multi-source dashboards + alerting).
- **OpenTelemetry (OTEL)** — a **vendor-neutral standard** and SDK for instrumenting apps to emit metrics, logs, and traces. Instrument once with OTEL, export to any backend — which is why the JD lists it.

**Monitoring vs observability (subtle but tested):** *monitoring* watches known signals (is CPU high?); *observability* lets you ask new questions about unknown failure modes.

## 6.2 SRE principles

**What it is.** **Site Reliability Engineering** — Google's discipline of applying software engineering to operations to make systems reliable and scalable.

**Core concepts (very common MCQs):**
- **SLI (Service Level Indicator)** — a **measured** metric of service health (e.g. % of requests under 300ms, success rate).
- **SLO (Service Level Objective)** — the **target** for an SLI (e.g. 99.9% of requests succeed). Internal goal.
- **SLA (Service Level Agreement)** — a **contract** with customers, with consequences (credits/penalties) if breached. *(Order of strictness: SLI measures → SLO targets → SLA promises.)*
- **Error budget** = **1 − SLO**. If your SLO is 99.9% availability, your error budget is 0.1% of unreliability you're "allowed" to spend. It **balances reliability vs. shipping speed**: budget left → ship features; budget exhausted → freeze changes and fix reliability.
- **Toil** — repetitive, manual, automatable operational work; SRE aims to **reduce toil via automation**.
- **Incident management** — detect → respond → mitigate → resolve → **blameless postmortem** (learn without blaming people). Key metrics: **MTTR** (mean time to recovery), **MTTD** (detect), **MTBF** (between failures).
- **The "four golden signals"** to monitor: **latency, traffic, errors, saturation**.

---

## ✅ Mock MCQ Set 6 — Observability & SRE

**Q53.** The three pillars of observability are:
- A) CPU, RAM, Disk
- B) Metrics, Logs, Traces
- C) Build, Test, Deploy
- D) Dev, Staging, Prod

**Answer: B.** Metrics (numeric time-series), logs (event records), and traces (request flows) are the three pillars.

---

**Q54.** Prometheus collects metrics primarily by:
- A) Having apps push to it over email
- B) Pulling/scraping metrics endpoints from targets
- C) Reading log files only
- D) Tracing every request

**Answer: B.** Prometheus is pull-based: it scrapes `/metrics` endpoints and stores time-series (queried via PromQL).

---

**Q55.** Which tool is a *vendor-neutral standard* for instrumenting apps to emit metrics, logs, and traces?
- A) Grafana
- B) OpenTelemetry (OTEL)
- C) Kibana
- D) Terraform

**Answer: B.** OTEL is the open instrumentation standard; you export to any backend. Grafana/Kibana are visualization layers.

---

**Q56.** In the ELK stack, Elasticsearch, Logstash, and Kibana respectively handle:
- A) Store/search, ingest/transform, visualize
- B) Visualize, store, ingest
- C) Ingest, visualize, store
- D) Trace, metric, log

**Answer: A.** Elasticsearch = store/search, Logstash = ingest/transform, Kibana = visualize.

---

**Q57.** Distributed tracing is *most* valuable for:
- A) Counting CPU cores
- B) Following a single request across multiple microservices to find where latency/errors occur
- C) Storing large files
- D) Encrypting traffic

**Answer: B.** Traces reveal the path and timing of a request across services — critical in microservice debugging.

---

**Q58.** An **SLO** is:
- A) A measured metric of health
- B) A target/objective for an SLI (e.g. 99.9% success)
- C) A legal contract with penalties
- D) An autoscaling policy

**Answer: B.** SLO = the target. The measured metric is the **SLI**; the customer contract is the **SLA**.

---

**Q59.** If your availability SLO is 99.9%, your **error budget** is:
- A) 99.9%
- B) 0.1% (the allowed unreliability = 1 − SLO)
- C) 0%
- D) Unlimited

**Answer: B.** Error budget = 1 − SLO = 0.1%. It's the reliability you can "spend" on risk/feature velocity.

---

**Q60.** In SRE, a **blameless postmortem** aims to:
- A) Identify who to fire
- B) Learn from an incident by focusing on systemic causes, not individual blame
- C) Avoid documenting incidents
- D) Increase toil

**Answer: B.** Blameless postmortems drive learning and systemic fixes without punishing individuals, encouraging honesty.

---

**Q61.** "Toil," in SRE, refers to:
- A) Writing new features
- B) Repetitive, manual, automatable operational work that SRE seeks to reduce
- C) Running unit tests
- D) Designing architecture

**Answer: B.** Toil is manual, repetitive ops work; reducing it via automation is a core SRE goal.

---

**Q62.** The four "golden signals" to monitor are:
- A) Latency, Traffic, Errors, Saturation
- B) CPU, RAM, Disk, Network
- C) Build, Test, Deploy, Release
- D) Read, Write, Update, Delete

**Answer: A.** Latency, traffic, errors, and saturation are the golden signals for user-facing system health.

---

# PART 7 — SECURITY & ENTERPRISE

The JD requires IAM, RBAC, SSO, secrets management, and network security for enterprise/hybrid/on-prem deployments.

## 7.1 Core security concepts

**Authentication vs Authorization (get this distinction right):**
- **Authentication (AuthN)** — verifying *who you are* (login, credentials, MFA).
- **Authorization (AuthZ)** — verifying *what you're allowed to do* (permissions).

**IAM (Identity and Access Management).** The system that manages identities and their permissions. Principle: **least privilege** — grant only the access needed.

**RBAC (Role-Based Access Control).** Permissions are attached to **roles**, and roles are assigned to users/groups/service accounts — instead of granting permissions to individuals directly. Easier to manage at scale. *(Kubernetes has its own RBAC: Roles/ClusterRoles + RoleBindings.)* Related: **ABAC** (attribute-based) grants access based on attributes/conditions.

**SSO (Single Sign-On).** One login grants access to many applications. Implemented with protocols like **SAML** and **OIDC/OAuth 2.0** (OIDC = identity layer on top of OAuth 2.0). Improves security and UX (fewer passwords, central control).

**Secrets management.** Never hardcode credentials/keys in code or images. Use a **secrets manager** — **HashiCorp Vault**, **GCP Secret Manager**, cloud KMS — for secure storage, access control, rotation, and audit.

**Network security.** Defense in depth: **firewalls** and **VPC** boundaries, **NetworkPolicies** (restrict pod-to-pod traffic in K8s), **private networking** (keep services off the public internet), and **TLS/mTLS** to encrypt traffic in transit (mTLS = both sides authenticate — often provided by a service mesh).

---

## ✅ Mock MCQ Set 7 — Security & Enterprise

**Q63.** Authentication vs authorization:
- A) Authentication = what you can do; Authorization = who you are
- B) Authentication = who you are; Authorization = what you're allowed to do
- C) They are identical
- D) Both mean encryption

**Answer: B.** AuthN verifies identity; AuthZ verifies permissions.

---

**Q64.** RBAC assigns permissions via:
- A) Directly to each individual user
- B) Roles that are then granted to users/groups/service accounts
- C) IP addresses only
- D) Random tokens

**Answer: B.** Role-Based Access Control groups permissions into roles and assigns roles to principals — scalable and auditable.

---

**Q65.** SSO (Single Sign-On) is commonly implemented with:
- A) SAML and OIDC/OAuth 2.0
- B) HTTP and FTP
- C) TCP and UDP
- D) HCL and YAML

**Answer: A.** SAML and OIDC (on OAuth 2.0) are the standard SSO/federation protocols.

---

**Q66.** The **least privilege** principle means:
- A) Give everyone admin to avoid blockers
- B) Grant only the minimum access needed to do the job
- C) Disable all access
- D) Rotate passwords weekly

**Answer: B.** Least privilege minimizes blast radius by granting only necessary permissions.

---

**Q67.** Where should application secrets (API keys, DB passwords) live?
- A) Hardcoded in the source code
- B) In a secrets manager (Vault, cloud Secret Manager) with access control and rotation
- C) In a public Git repo
- D) In the container image as plain text

**Answer: B.** Secrets belong in a managed secrets store — never hardcoded, imaged, or committed.

---

**Q68.** mTLS (mutual TLS) differs from regular TLS because:
- A) It's unencrypted
- B) Both client and server authenticate each other (not just the server)
- C) It only works on localhost
- D) It replaces IAM

**Answer: B.** In mTLS both parties present certificates and authenticate — commonly enforced by a service mesh for service-to-service trust.

---

**Q69.** A Kubernetes **NetworkPolicy** is used to:
- A) Autoscale pods
- B) Restrict which pods can communicate with which (network segmentation)
- C) Store secrets
- D) Build images

**Answer: B.** NetworkPolicies control allowed pod-to-pod/ingress-egress traffic — a key in-cluster security control.

---

# PART 8 — HIGHLY DESIRABLE / ADVANCED TOPICS

The "highly desirable" JD items: service mesh, workflow orchestration tools, Platform Engineering/IDP, and FinOps.

## 8.1 Service Mesh (Istio, Linkerd)

**What it is.** A dedicated **infrastructure layer that handles service-to-service communication** for you, without changing application code.

**What it does.** Adds **traffic management** (routing, retries, timeouts, circuit breaking), **security** (automatic **mTLS** between services), and **observability** (metrics/traces for all service traffic) — uniformly across your microservices.

**How it works:**
- A **sidecar proxy** is injected next to each service (Istio uses **Envoy**); all traffic flows through these proxies (the **data plane**).
- A **control plane** configures the proxies (policies, certificates, routing).
- **Istio** = feature-rich, powerful, heavier. **Linkerd** = lighter, simpler, focused. (Newer "ambient"/sidecar-less modes reduce overhead.)

## 8.2 Workflow orchestration tools

**What it is.** Systems that coordinate multi-step processes reliably (with retries, state, scheduling). *(Different from "model orchestration" — this is about durable execution and data/task pipelines.)*

**The three named in the JD:**
- **Temporal** — **durable execution**: you write workflows as code and Temporal guarantees they run to completion despite crashes, handling **state, retries, timeouts, and long-running** processes automatically. Great for reliable agent/business workflows.
- **Airflow** — the classic **DAG-based scheduler** for **batch data pipelines** (ETL). You define a Directed Acyclic Graph of tasks with schedules and dependencies.
- **Dagster** — a modern **data orchestrator** built around **assets** (the data you produce) with strong typing, testing, and observability.

**Quick differentiator:** Temporal = durable *application/workflow* execution; Airflow/Dagster = *data pipeline* orchestration (Airflow task-centric, Dagster asset-centric).

## 8.3 Platform Engineering / Internal Developer Platform (IDP)

**What it is.** The practice of building an **Internal Developer Platform** — a self-service layer that lets developers ship software without deep infra expertise.

**What it does.** Provides **"golden paths"** (paved, opinionated defaults), self-service provisioning, and sensible abstractions so developers **reduce cognitive load** and move faster, while the platform team encodes best practices, security, and standards once.

**How it works:** a platform team treats the platform as a **product** for internal developers. A common building block is a **developer portal** like **Backstage** (software catalog, templates, docs). The IDP wraps Kubernetes, CI/CD, IaC, and observability behind simple self-service interfaces.

## 8.4 FinOps

**What it is.** **Financial Operations** for the cloud — a cultural/operational practice bringing **financial accountability** to variable cloud (and AI) spending.

**What it does.** Gives teams **cost visibility, allocation, forecasting, and optimization**, so engineering, finance, and product make cost-aware decisions together. Phases: **Inform → Optimize → Operate**.

**How it works — especially for AI/GPU workloads (the JD's "FinOps and cost optimization for AI workloads"):**
- **Track cost per token / per request** and per model (the model gateway helps here).
- **Right-size** GPUs/instances; use **autoscaling** and **scale-to-zero** for idle services.
- Use **spot/preemptible** instances for tolerant workloads.
- **Cache** repeated LLM responses; **route** cheap prompts to smaller/cheaper models.
- **Batch** to raise GPU utilization; **quantize** to fit smaller/cheaper hardware.
- **Tag/label** resources for cost allocation and set **budgets/alerts**.

---

## ✅ Mock MCQ Set 8 — Advanced Topics

**Q70.** A service mesh (e.g. Istio) primarily provides service-to-service traffic management, mTLS, and observability by:
- A) Rewriting application code
- B) Injecting sidecar proxies that all traffic flows through, configured by a control plane
- C) Replacing Kubernetes
- D) Acting as a vector database

**Answer: B.** Sidecars (data plane) handle traffic; a control plane configures them — no app code changes required.

---

**Q71.** Which tool is designed for **durable workflow execution** (guaranteeing multi-step processes complete despite failures)?
- A) Airflow
- B) Temporal
- C) Prometheus
- D) Istio

**Answer: B.** Temporal specializes in durable execution — persisting workflow state and handling retries/timeouts. Airflow targets batch data DAGs.

---

**Q72.** Apache Airflow is best known for:
- A) Serving LLMs
- B) Scheduling DAG-based batch data pipelines with task dependencies
- C) Service mesh networking
- D) Secrets management

**Answer: B.** Airflow orchestrates DAGs of tasks on schedules — the classic ETL/data-pipeline orchestrator.

---

**Q73.** The core goal of Platform Engineering / an IDP is to:
- A) Remove developers from the process
- B) Provide self-service "golden paths" that reduce developer cognitive load while encoding best practices
- C) Eliminate Kubernetes
- D) Increase manual ticket-based provisioning

**Answer: B.** An IDP offers paved, self-service paths so developers ship faster without deep infra knowledge.

---

**Q74.** Which is a legitimate FinOps technique for reducing LLM/AI cost?
- A) Always use the largest model for every request
- B) Route simple prompts to cheaper/smaller models, cache repeated responses, and use spot GPUs
- C) Disable monitoring
- D) Turn off autoscaling entirely

**Answer: B.** Model routing, caching, right-sizing, batching, and spot instances all reduce AI spend while maintaining service.

---

**Q75.** Backstage is commonly used as:
- A) A GPU inference server
- B) A developer portal (software catalog + templates) at the heart of an IDP
- C) A consensus algorithm
- D) A quantization method

**Answer: B.** Backstage is a popular open-source developer portal used to build Internal Developer Platforms.

---

**Q76.** Compared to Istio, Linkerd is generally:
- A) Heavier and more complex
- B) Lighter and simpler, focused on core mesh features
- C) Not a service mesh
- D) A database

**Answer: B.** Linkerd emphasizes simplicity and low overhead; Istio is more feature-rich but heavier.

---

# 🎯 QUICK-REFERENCE CHEAT SHEET

Skim this the night before.

| Concept | One-line memory hook |
|---|---|
| **Token** | Subword unit the model processes |
| **Context window** | Max tokens (prompt+output) at once |
| **Embedding** | Text → vector; similar meaning = close vectors |
| **Vector DB** | Fast ANN nearest-neighbor over embeddings (HNSW/IVF) |
| **RAG** | Retrieve context → inject into prompt → grounded answer |
| **RAG indexing order** | Chunk → embed → store |
| **Agent** | LLM loop: reason → act (tools) → observe |
| **Workflow vs Agent** | Predefined paths vs LLM directs itself |
| **Model Gateway** | Unified proxy over many LLM providers (routing/fallback/cache) |
| **vLLM** | High-throughput serving; PagedAttention + continuous batching |
| **Ollama** | Easy local LLM running (dev) |
| **Quantization** | Lower precision (INT8/INT4) → less memory, small accuracy loss |
| **Latency vs Throughput** | Per-request speed vs requests/sec capacity |
| **AgentOps** | DevOps for agents: trace, eval, cost, guardrails |
| **GKE** | Managed Kubernetes |
| **Cloud Run** | Serverless containers, scale-to-zero |
| **BigQuery** | Serverless columnar data warehouse (OLAP) |
| **Pub/Sub** | Managed pub/sub messaging; at-least-once → be idempotent |
| **IAM** | Who (principal) can do what (role) on which resource |
| **VPC** | Software-defined private network |
| **Container vs VM** | Shared kernel (namespaces/cgroups) → lighter than VM |
| **Pod** | Smallest deployable K8s unit |
| **Deployment** | Stateless apps, rolling updates (manages ReplicaSets) |
| **StatefulSet** | Stateful apps, stable identity/storage |
| **DaemonSet** | One pod per node |
| **Service** | Stable endpoint/LB for pods |
| **HPA / VPA / Cluster Autoscaler** | Scale replicas / pod size / nodes |
| **Liveness vs Readiness** | Restart if unhealthy / receive traffic when ready |
| **CAP** | Under partition: choose Consistency or Availability |
| **Idempotency** | Safe to apply an operation repeatedly |
| **EDA** | Services communicate via async events through a broker |
| **Terraform** | Declarative IaC (HCL); state file; init→plan→apply |
| **GitOps** | Git = source of truth; agent (ArgoCD/Flux) reconciles cluster |
| **Blue-green / Canary** | Two envs + switch / small % first |
| **Observability pillars** | Metrics, Logs, Traces |
| **Prometheus** | Pull/scrape metrics; PromQL |
| **OTEL** | Vendor-neutral instrumentation standard |
| **SLI / SLO / SLA** | Measured / target / contract |
| **Error budget** | 1 − SLO (allowed unreliability) |
| **Golden signals** | Latency, Traffic, Errors, Saturation |
| **AuthN vs AuthZ** | Who you are vs what you can do |
| **RBAC** | Permissions via roles → assigned to principals |
| **SSO** | One login, many apps (SAML, OIDC) |
| **mTLS** | Both sides authenticate (often via service mesh) |
| **Service Mesh** | Sidecar proxies: traffic mgmt + mTLS + observability |
| **Temporal / Airflow / Dagster** | Durable exec / batch DAGs / asset-based data orchestration |
| **IDP** | Self-service golden paths for developers (e.g. Backstage) |
| **FinOps** | Cloud cost accountability: Inform → Optimize → Operate |

---

# 📚 RESOURCES

**Practice & assessment format (HackerEarth):**
- **HackerEarth Practice** — free coding + MCQ practice: `hackerearth.com/practice`
- **HackerEarth Practice Test** — take one to learn the exact test UI *before* your real assessment (it mirrors the question types your company test will use). Companies build AI Engineer tests from the JD, so expect MCQs across the domains above plus possibly a coding/ML task.

**Foundations (LLMs, RAG, agents):**
- Anthropic docs & "Building effective agents" (the workflows-vs-agents framing) — `docs.anthropic.com`
- OpenAI / Azure OpenAI docs for model APIs and function calling
- Vector DB docs: Pinecone, Qdrant, Weaviate, `pgvector` (all have "learn"/concept sections)
- vLLM docs (PagedAttention, continuous batching); Hugging Face TGI docs; Ollama docs

**Cloud / GCP:**
- Google Cloud Skills Boost (free labs) and official GCP docs for GKE, Cloud Run, BigQuery, Pub/Sub, IAM, VPC
- GCP "Architecture Center" for reference patterns

**Kubernetes & distributed systems:**
- **kubernetes.io** official tutorials ("Kubernetes Basics" interactive)
- *Kubernetes Up & Running* (book); "Designing Data-Intensive Applications" by Martin Kleppmann (the distributed-systems bible)

**IaC / DevOps / GitOps:**
- **developer.hashicorp.com/terraform** (tutorials); ArgoCD & Flux official docs
- CNCF landscape to place tools in context

**Observability & SRE:**
- Prometheus & Grafana docs; **opentelemetry.io**
- **Google SRE Books** (free online: "Site Reliability Engineering" and "The SRE Workbook") — the source for SLI/SLO/error budgets

**Advanced:**
- Istio / Linkerd docs; Temporal / Airflow / Dagster docs; **Backstage.io**; **FinOps Foundation** (`finops.org`) framework

---

# 🗓️ SUGGESTED STUDY PLAN (fundamentals first)

1. **Days 1–2 — Foundations (Part 1).** Be able to explain tokens, embeddings, vector DBs, the RAG pipeline order, inference/decoding, and the agent loop *out loud*. Do MCQ Set 1.
2. **Days 3–4 — AI Systems & AgentOps (Part 2).** Gateways, self-hosted serving (vLLM/Ollama), latency-vs-throughput, quantization/batching, AgentOps. Do Set 2. *(These two parts are the AI core the role centers on — over-index here.)*
3. **Day 5 — GCP (Part 3).** Memorize the service-to-purpose mapping. Do Set 3.
4. **Days 6–7 — Kubernetes + distributed systems (Part 4).** The densest area: object types, the three autoscalers, probes, CAP, idempotency, EDA. Do Set 4.
5. **Day 8 — IaC/DevOps/GitOps (Part 5).** Terraform workflow + state, CI/CD, deployment strategies, GitOps reconciliation. Do Set 5.
6. **Day 9 — Observability & SRE (Part 6).** Three pillars, Prometheus/OTEL, SLI/SLO/SLA + error budget. Do Set 6.
7. **Day 10 — Security + Advanced (Parts 7–8).** AuthN/AuthZ, RBAC, SSO, secrets, mesh, orchestration tools, IDP, FinOps. Do Sets 7–8.
8. **Day 11 — Cheat sheet review + take a HackerEarth practice test** to lock in the format.

**How to self-test:** cover the answers, attempt each MCQ cold, and for every concept force yourself to say *what it is → what it does → how it works* in one breath. If you can teach it simply, you know it.

---

*This is a study aid built from your JD. The MCQs are original practice questions modeled on the concept areas — not reproductions of any proprietary assessment. Verify fast-moving tool specifics against official docs before your test.*
