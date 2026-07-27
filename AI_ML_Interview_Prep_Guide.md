# AI/ML, GenAI & MLOps Interview Prep Guide
### Tailored to your background: RAG/Agentic AI, MLOps, AIOps, Full-Stack ML

---

## HOW TO USE THIS GUIDE
Each section moves basics → advanced. For every concept: **what it is → how it works → a short example → a likely follow-up question**. At the end there's a section mapping direct questions to *your own resume bullets*, since interviewers will drill into your Bosch projects specifically.

---

# SECTION 1: MACHINE LEARNING FUNDAMENTALS

### Q1. Supervised vs Unsupervised vs Reinforcement Learning?
- **Supervised**: learn a mapping from labeled input→output (e.g., predicting build success/failure — your Predictive Build Optimization project).
- **Unsupervised**: find structure in unlabeled data (e.g., clustering, anomaly detection in your AIOps work).
- **Reinforcement**: an agent learns via reward/penalty through interaction with an environment.

**Follow-up**: "Which did you use in your build-prediction system?" → Supervised (Random Forest/XGBoost, labeled with pass/fail build outcomes).

### Q2. Bias-Variance Tradeoff?
- **Bias**: error from overly simplistic assumptions (underfitting).
- **Variance**: error from sensitivity to training data noise (overfitting).
- Goal: minimize total error = bias² + variance + irreducible error.
- **Example**: A linear model on non-linear build-failure data → high bias. A very deep, unpruned decision tree → high variance (memorizes training builds, fails on new ones).

### Q3. Overfitting vs Underfitting — how do you detect and fix?
- **Detect**: large gap between train accuracy and validation/test accuracy = overfitting. Both low = underfitting.
- **Fix overfitting**: more data, regularization (L1/L2), dropout, early stopping, pruning trees, cross-validation, simpler model.
- **Fix underfitting**: more features, more complex model, reduce regularization, train longer.

### Q4. Random Forest vs XGBoost — how do they actually work, and why did you pick both?
- **Random Forest**: *bagging* — trains many decision trees independently on random subsets of data/features (bootstrap sampling), then averages/votes. Reduces variance, robust to overfitting, parallelizable.
- **XGBoost**: *boosting* — trains trees sequentially, each new tree corrects the residual errors of the previous ensemble, using gradient descent on a loss function, with regularization built in. Reduces bias, usually higher accuracy but more prone to overfitting if untuned.
- **Why both in your project**: RF gives a robust baseline + interpretability (feature importance for .HEX-impact detection); XGBoost squeezes out extra accuracy on the harder to separate cases. Ensembling/comparing both is a common production pattern.

**Follow-up**: "How do you prevent XGBoost from overfitting?" → `max_depth`, `min_child_weight`, `subsample`, `colsample_bytree`, learning rate (`eta`) + early stopping on a validation set.

### Q5. Precision, Recall, F1, ROC-AUC — when do you use which?
- **Precision** = TP/(TP+FP) — "of predicted positives, how many were right." Matters when false positives are costly (e.g., flagging a build as "needs full rebuild" when it didn't — wastes compute).
- **Recall** = TP/(TP+FN) — "of actual positives, how many did we catch." Matters when false negatives are costly (missing a real .HEX-impact build).
- **F1** = harmonic mean of precision & recall — balances both.
- **ROC-AUC**: measures ranking quality across all thresholds; good for balanced classes. For imbalanced classes (rare build failures), prefer **PR-AUC**.

**Follow-up (very likely for you)**: "In your build-prediction system, which metric mattered more?" → Likely recall-leaning (missing a real full-rebuild need causes downstream failures) but tuned with a business-cost-aware threshold, not a fixed 0.5 cutoff.

### Q6. Feature Engineering — give an example from your work.
Feature engineering = transforming raw data into signals a model can learn from. Example: turning raw changelogs/commit diffs into structured features (files touched, module dependency graph distance, historical failure rate of touched files, commit size) for the build-prediction model.

### Q7. Time-Series Forecasting — ARIMA vs Prophet vs ML-based approaches?
- **ARIMA**: classical statistical model — AutoRegressive (past values) + Integrated (differencing for stationarity) + Moving Average (past errors). Good for stable, linear seasonal patterns, needs stationarity.
- **Prophet**: additive model (trend + seasonality + holidays), robust to missing data, easier to tune, good for business time series.
- **ML-based (XGBoost/LSTM)**: better when you have many exogenous features (not just the historical series itself) — e.g., your Digital Wallet Balance Forecasting likely used feature-engineered ML regression (spend velocity, day-of-week, historical balance trend) rather than pure ARIMA.

**Follow-up**: "How did you validate a time-series model?" → Never random train/test split (data leakage from the future) — use **time-based split / walk-forward validation**.

### Q8. Recommender Systems — Collaborative Filtering, explain the mechanics.
- **User-based CF**: find users similar to you (by rating/behavior vector similarity — cosine similarity), recommend what similar users liked.
- **Item-based CF**: find items similar to items you've interacted with.
- **Matrix Factorization (e.g., SVD)**: decomposes the user-item interaction matrix into latent factor matrices to predict missing entries (what a user would rate an unseen item).
- **Cold-start problem**: new users/items have no interaction history → mitigated with content-based features or hybrid approaches.

**Follow-up (maps to your Upsell Engine)**: "How did you measure a 15-20% lift in transaction value?" → A/B test comparing recommendation-driven upsells vs a control group, tracked via average order value.

### Q9. Anomaly Detection — supervised vs unsupervised approaches?
- **Supervised**: needs labeled anomalies (rare in practice).
- **Unsupervised** (your AIOps use case): Isolation Forest, statistical thresholds (z-score, moving average + std dev bands), clustering-based (DBSCAN — points not belonging to any dense cluster = anomalies), or time-series specific (STL decomposition + residual thresholding, Prophet's built-in anomaly flagging).
- **Why unsupervised in AIOps**: system failures are rare and unlabeled in real-time — you can't wait for labeled failure data.

---

# SECTION 2: DEEP LEARNING & NLP BASICS

### Q10. What is an embedding?
A dense vector representation of data (text, image, etc.) in continuous space where semantic similarity ≈ geometric proximity (cosine similarity/distance). "king" and "queen" are close; "king" and "banana" are far.

### Q11. Explain the Transformer architecture (high level).
- **Self-Attention**: for each token, computes how much it should "attend to" every other token via Query, Key, Value vectors — `softmax(QKᵀ/√d)V`. Lets the model capture long-range dependencies in parallel (unlike RNNs which process sequentially).
- **Multi-head attention**: runs several attention computations in parallel, each capturing different relationship types.
- **Positional encoding**: since attention has no inherent order-awareness, position info is injected explicitly.
- **Feed-forward + residual connections + layer norm** stacked in blocks (encoder/decoder).

### Q12. Encoder-only vs Decoder-only vs Encoder-Decoder models?
- **Encoder-only** (BERT): bidirectional context, good for classification/embeddings, not generative.
- **Decoder-only** (GPT-family, most modern LLMs): autoregressive, generates text left-to-right, predicts next token.
- **Encoder-Decoder** (T5, original Transformer): good for seq2seq tasks like translation/summarization.

### Q13. How does a Large Language Model actually generate text?
It predicts a probability distribution over the next token given prior tokens, samples/selects a token (via greedy, temperature sampling, top-k, top-p/nucleus sampling), appends it, and repeats — autoregressive generation.

---

# SECTION 3: GENERATIVE AI / LLM ENGINEERING (your core strength area)

### Q14. What is RAG (Retrieval-Augmented Generation) and why use it?
RAG = combining a retrieval system (search over a knowledge base) with an LLM's generation, so the model answers using *retrieved, grounded* context instead of relying purely on parametric memory. Reduces hallucination, allows using up-to-date/private data without retraining.

**Pipeline**:
1. **Ingest**: chunk documents → embed chunks → store in vector DB.
2. **Query time**: embed user query → similarity search in vector DB → retrieve top-k relevant chunks.
3. **Augment**: inject retrieved chunks into the LLM prompt as context.
4. **Generate**: LLM produces an answer grounded in that context.

**Follow-up (maps directly to your work)**: "You mention 94% retrieval precision — how is that measured?" → Typically: for a labeled eval set of (query, relevant-doc) pairs, precision@k = fraction of top-k retrieved chunks that are actually relevant. You'd have built/curated a golden eval set from real troubleshooting queries.

### Q14b. RAG Evaluation Metrics — Precision, Precision@K, Recall@K, MRR (deep dive)

This is one of the most likely deep-dive areas for you given your "94% retrieval precision" claim — interviewers will want to see you actually understand the math, not just the number.

**Setup for all these metrics**: for a given query, you have a **retrieved list** (the top-k chunks/documents your retriever returned, usually ordered by similarity score) and a **ground-truth relevant set** (the chunks that are *actually* relevant to that query, from a labeled eval dataset).

---

**1. Precision (plain, unranked)**
$$Precision = \frac{\text{Number of retrieved items that are relevant}}{\text{Total number of retrieved items}}$$

- Answers: *"Of everything I retrieved, how much of it was actually useful?"*
- **Worked example**: You retrieve 10 chunks for a query. 8 of them are actually relevant to answering the query, 2 are noise. Precision = 8/10 = **0.8 (80%)**.
- **Where it hurts you**: high precision but low recall means your system is *conservative* — what it gives you is trustworthy, but it may be missing relevant chunks entirely (silently incomplete answers).

---

**2. Precision@K**
Same idea as Precision, but explicitly restricted to only the **top K** results returned (since in RAG you usually only feed the top-k chunks into the LLM context, so what happens beyond position K doesn't matter).

$$Precision@K = \frac{\text{Relevant items in top K results}}{K}$$

- **Worked example**: You retrieve the top 5 chunks (K=5) for a troubleshooting query. Of those 5, 4 are genuinely relevant to the user's issue. Precision@5 = 4/5 = **0.8**.
- **Why K matters**: Precision@3 and Precision@10 for the *same system* can look very different. A system can have high Precision@3 (great top results) but mediocre Precision@10 (starts pulling in irrelevant chunks as K grows) — this is normal and expected, since relevance naturally drops off further down a ranked list.
- **In your RAG system**: if your LLM's context window only fits, say, the top 5 chunks per query, Precision@5 is the metric that actually reflects real-world answer quality — Precision@50 would be almost meaningless to report.

---

**3. Recall@K**
Answers a different question: *"Of ALL the relevant chunks that exist in the entire knowledge base for this query, how many did I actually manage to surface in my top K?"*

$$Recall@K = \frac{\text{Relevant items in top K results}}{\text{Total relevant items that exist (anywhere in the corpus)}}$$

- **Worked example**: Suppose for a given query there are 6 truly relevant chunks somewhere across your entire indexed knowledge base (documentation + build logs). Your system retrieves the top 5 chunks, and 4 of those 6 relevant ones appear in that top 5. Recall@5 = 4/6 = **0.67 (67%)**.
- **Precision vs Recall@K — the core tension**: increasing K almost always increases (or keeps flat) Recall@K (you're casting a wider net, so you can only find more or equal relevant items) — but it usually decreases Precision@K (you're diluting your top results with more marginal/irrelevant ones). This precision-recall trade-off is fundamental and interviewers love asking about it.
- **Why Recall@K matters more than people think in RAG**: if a genuinely relevant chunk never makes it into the top K fed to the LLM, the LLM literally cannot use that information — no amount of good prompting fixes a recall failure. This is why many production RAG systems use a **two-stage retrieval**: retrieve a large candidate set with high recall (e.g., top 50 via a fast/cheap method), then **re-rank** down to a small, high-precision top-k (e.g., top 5) using a more expensive/accurate re-ranker model before passing to the LLM.

---

**4. MRR — Mean Reciprocal Rank**
Measures *how quickly* the first relevant result appears in the ranked list — useful when you mainly care about getting **one** good answer near the top (not necessarily all relevant chunks).

For a single query:
$$Reciprocal\ Rank = \frac{1}{\text{rank position of the first relevant result}}$$

Then averaged across all queries in your eval set:
$$MRR = \frac{1}{|Q|}\sum_{i=1}^{|Q|}\frac{1}{rank_i}$$

- **Worked example**:
  - Query A: the first relevant chunk appears at position 1 → Reciprocal Rank = 1/1 = **1.0**
  - Query B: the first relevant chunk appears at position 3 → Reciprocal Rank = 1/3 = **0.33**
  - Query C: the first relevant chunk appears at position 5 → Reciprocal Rank = 1/5 = **0.2**
  - MRR = (1.0 + 0.33 + 0.2) / 3 = **0.51**
- **Why it's useful**: MRR heavily penalizes systems that bury the right answer deep in the results, and rewards systems that consistently put a good answer at (or near) rank 1 — even if it never bothers looking at whether there were *other* relevant chunks further down. This makes it a great metric for "single correct answer" style retrieval (e.g., "find the one doc that explains this exact error code"), but a poor metric if a query genuinely needs *multiple* relevant chunks combined (where Recall@K is more appropriate).
- **MRR = 1.0 (perfect)** means every single query in your eval set had its first relevant result at rank 1.

---

**Quick comparison table — which metric to reach for**

| Metric | Question it answers | Best used when... |
|---|---|---|
| Precision | Of what I retrieved, how much was relevant? | You care about noise/junk in your results |
| Precision@K | Of my top K, how much was relevant? | Your system only ever uses the top K (e.g., LLM context limit) |
| Recall@K | Of everything relevant that exists, how much did I find in top K? | Missing a relevant chunk is costly (incomplete/wrong answers) |
| MRR | How high up did the *first* good result rank? | You need one correct answer fast, ranking order matters most |

**Follow-up you should expect**: *"Your resume says 94% retrieval precision — was that Precision or Precision@K, and what was K?"* Be ready to state this precisely (e.g., "Precision@5, evaluated on a held-out set of real troubleshooting queries with human-labeled relevant chunks per query") — vague answers here are an easy way to lose credibility on a strong resume claim.

Other RAG-specific metrics worth knowing the names of, even briefly:
- **NDCG (Normalized Discounted Cumulative Gain)**: like Recall/Precision but accounts for *ranking order* and *graded relevance* (not just binary relevant/irrelevant) — a highly relevant chunk at rank 1 scores more than a marginally relevant chunk at rank 1.
- **Hit Rate@K**: binary — did *at least one* relevant chunk appear in the top K? (yes/no per query, then averaged). Simpler than Recall@K, ignores *how many* relevant chunks were found.
- **Faithfulness / Groundedness** (end-to-end RAG metric, not just retrieval): does the LLM's generated answer actually stay true to the retrieved context, or does it hallucinate beyond it? Often scored via an LLM-as-judge approach.
- **Answer Relevance** (end-to-end): does the final generated answer actually address the user's query, independent of whether it's grounded? A RAG system can be faithful to context yet still miss the user's actual question.

---

### Q15. What is semantic chunking, and why does chunking strategy matter?
Naively splitting documents by fixed character/token count can break sentences/logical units mid-thought, hurting retrieval quality. **Semantic chunking** splits text at natural boundaries (paragraphs, sections, or using embedding-similarity shifts) to keep each chunk coherent and self-contained.

**Trade-offs**:
- Too small chunks → lose context, need more chunks to answer.
- Too large chunks → dilute relevance, waste context window, retrieval precision drops.
- Common approach: chunk with overlap (e.g., 500 tokens, 50-token overlap) to preserve boundary context.

### Q16. What is a vector database and how does similarity search work (FAISS/Pinecone/Chroma)?
Stores high-dimensional embedding vectors + metadata, and supports fast **Approximate Nearest Neighbor (ANN)** search — because exact nearest-neighbor search is O(n) per query and too slow at scale.

- **FAISS** (Facebook AI Similarity Search): a library (not a managed DB) — uses indexes like IVF (Inverted File Index — clusters vectors, searches only relevant clusters) or HNSW (Hierarchical Navigable Small World graphs — graph-based approximate search, very fast, high recall). Great for self-hosted, high-performance, in-memory scale.
- **Pinecone**: fully managed cloud vector DB, handles scaling/sharding/metadata filtering for you.
- **Chroma**: lightweight, open-source, good for local/prototype RAG apps.

**Similarity metrics**: cosine similarity, dot product, or Euclidean (L2) distance — choice depends on how embeddings were trained/normalized.

**Follow-up**: "Why FAISS over Pinecone in your enterprise setup?" → Likely: on-prem/data-residency requirements for automotive OEM data (Audi, Porsche etc.), lower latency for internal indexing at scale, and cost control vs a managed SaaS vector DB.

### Q17. RAG vs Fine-tuning vs Prompt Engineering — when do you use each?
- **Prompt engineering**: cheapest/fastest — reshape instructions/examples to steer behavior without changing the model. Good first lever.
- **RAG**: when you need the model to use current, private, or large-volume factual knowledge it wasn't trained on, without retraining. Easily updatable (just re-index).
- **Fine-tuning**: when you need to change the model's *behavior/style/format* consistently, or teach it a narrow specialized task, and you have enough quality labeled examples. More expensive, harder to update (retraining needed), doesn't reliably add new factual knowledge — it's better at teaching a *pattern* than a fact.
- **In practice**: many production systems combine RAG (for facts) + light fine-tuning or prompt engineering (for tone/format) + function calling (for actions).

### Q18. What is Function/Tool Calling in LLMs?
The model is given a set of tool schemas (name, description, parameters as JSON schema). Instead of only generating text, it can output a structured request to call a tool (e.g., `get_build_status(build_id)`), the calling application executes the actual function, and feeds the result back to the model to continue reasoning/responding. This is how LLMs take *actions* rather than just talk.

### Q19. What is Agentic AI / Multi-Agent Orchestration?
An "agent" = an LLM given a goal, tools, and a loop that lets it **plan → act (call tools) → observe results → re-plan** until the goal is achieved, rather than a single one-shot prompt→response.

**Multi-agent systems**: decompose a complex task across specialized agents (e.g., a "planner" agent, a "retriever" agent, a "coder" agent, a "critic/reviewer" agent) that communicate, often coordinated by an orchestrator. Benefits: separation of concerns, smaller focused prompts per agent, can run steps in parallel.

### Q20. LangChain vs LangGraph — what's the actual difference?
- **LangChain**: a framework providing building blocks — prompt templates, chains (sequential LLM calls), retrievers, memory, tool wrappers, integrations with vector DBs/LLM providers. Good for linear or simple branching pipelines.
- **LangGraph**: built on top of LangChain concepts but models the workflow as an explicit **graph/state machine** — nodes (steps/agents) and edges (transitions, including conditional/looping edges), with a shared, typed state object passed between nodes. Better suited for **agentic, cyclical, multi-step workflows** (e.g., "retry if validation fails," "loop until the agent decides it's done") that plain linear chains struggle to express cleanly.

**Follow-up (maps to your RAG project)**: "Why LangGraph over a simple LangChain chain for your troubleshooting assistant?" → The workflow likely needed conditional branching (e.g., re-retrieve if initial context insufficient, route to different subtools depending on which of the 21 toolchain components was involved) — a graph makes that control flow explicit and debuggable versus a linear chain.

### Q21. What is hallucination in LLMs, and how do you mitigate it?
The model generates plausible-sounding but factually incorrect or unsupported content. Mitigations: RAG (ground answers in retrieved evidence), lower temperature, explicit "answer only from the provided context, say 'I don't know' otherwise" instructions, citation/attribution requirements, output validation/guardrails, human-in-the-loop review for high-stakes outputs.

### Q22. What is prompt engineering — name a few concrete techniques.
- **Zero-shot / Few-shot prompting**: giving 0 or a handful of examples in the prompt.
- **Chain-of-thought (CoT)**: asking the model to "think step by step" before answering — improves reasoning accuracy on multi-step problems.
- **Role/system prompting**: setting persona/constraints upfront.
- **Structured output prompting**: instructing strict JSON/XML output for reliable downstream parsing.
- **Self-consistency**: sample multiple reasoning paths, take majority vote answer.

### Q23. What is Semantic Search vs Keyword Search?
- **Keyword (lexical) search** (e.g., BM25/TF-IDF): matches exact/similar words; fast, precise for exact terms, but misses synonyms/paraphrasing.
- **Semantic search**: matches by *meaning* using embeddings — finds relevant results even with no shared keywords.
- **Hybrid search** (common in production RAG): combines both (e.g., BM25 + vector search, merged via reciprocal rank fusion) for best of both — precision on exact terms (error codes, function names) + recall on conceptual queries.

**Follow-up**: "For build-log troubleshooting, why might hybrid search matter?" → Log/error data has exact identifiers (error codes, file names) where keyword match is critical, plus natural language questions where semantic match wins — hybrid covers both.

---

# SECTION 4: MLOPS

### Q24. What is MLOps and how is it different from DevOps?
MLOps extends DevOps practices (CI/CD, automation, monitoring) to the ML lifecycle, but adds ML-specific concerns: **data versioning, model versioning, experiment tracking, model drift, retraining pipelines, and reproducibility of stochastic training processes** — not just code deployment.

### Q25. Describe the full ML lifecycle end-to-end.
Data collection → data validation/cleaning → feature engineering → experiment tracking (multiple model/hyperparameter trials) → model evaluation → model registry (versioned, approved models) → deployment/serving → monitoring (performance, drift) → retraining trigger → repeat.

### Q26. What is MLflow and what problem does it solve?
An open-source platform with 4 main components:
- **Tracking**: logs parameters, metrics, artifacts for each experiment run — lets you compare runs.
- **Projects**: packaging for reproducible runs.
- **Model Registry**: central versioned store for models, with stage transitions (Staging → Production → Archived), enabling rollback and lineage tracking.
- **Model Serving**: deploy registered models as REST endpoints.

**Follow-up (your resume)**: "How did model versioning help your build-prediction system?" → Enabled rollback if a new model regressed on certain modules, and reproducibility — tracing exactly which data/hyperparameters produced a deployed model.

### Q27. What is CI/CD vs CT (Continuous Training) in ML?
- **CI**: automatically test code/data/model validation on every change.
- **CD**: automatically deploy a validated model to production.
- **CT**: automatically retrain the model when triggered (new data available, or drift detected) without manual intervention — unique to ML pipelines.

### Q28. What is Data Drift vs Model/Concept Drift?
- **Data drift**: the distribution of input features changes over time (e.g., codebase changes shift what "typical" commits look like).
- **Concept drift**: the relationship between inputs and the target changes (e.g., what causes build failures changes as tooling changes) — model's learned patterns become stale even if input distribution looks similar.
- **Detection**: statistical tests (KS test, PSI - Population Stability Index), monitoring prediction confidence distributions, tracking live accuracy against delayed ground truth.

### Q29. How do you decide when to retrain a model?
Trigger-based (drift detected beyond threshold), schedule-based (e.g., weekly), or performance-based (live accuracy/precision drops below SLA) — ideally automated as part of a CT pipeline rather than manual.

### Q30. What is a feature store, and why use one?
A centralized system storing curated, versioned features so training and serving use *identical* feature computation logic — prevents training-serving skew (a top real-world cause of model failures in production).

### Q31. Explain Model Governance.
Policies/processes ensuring models are auditable, explainable, fair, and compliant before/after deployment — includes approval workflows, access control on the model registry, bias/fairness checks, and documentation of model lineage (what data/code produced it).

---

# SECTION 5: AIOPS & OBSERVABILITY

### Q32. What is AIOps?
Applying ML/AI to IT operations data (logs, metrics, traces, events) to automate anomaly detection, root cause analysis, and remediation — reducing manual monitoring effort and Mean Time To Resolution (MTTR).

### Q33. Metrics vs Logs vs Traces — the three pillars of observability.
- **Metrics**: numeric time-series measurements (CPU %, latency, error rate) — good for trends/alerting, cheap to store.
- **Logs**: discrete timestamped event records — good for detailed debugging of a specific incident.
- **Traces**: track a single request's journey across distributed services — good for pinpointing *where* in a microservices chain latency/failure occurred.

### Q34. How does Root Cause Analysis (RCA) work in an automated AIOps system?
Typically: **event correlation** — grouping related alerts/anomalies across services in a time window (since one root failure often cascades into many symptom alerts), combined with dependency graphs (service topology) to trace symptoms back to the likely origin, sometimes ranked by causal/statistical scoring (e.g., anomaly score + upstream dependency weighting).

### Q35. What is MTTR and how do you reduce it?
Mean Time To Resolution/Repair. Reduced via: faster detection (predictive alerting before failure, not just after), automated RCA (skip manual log-diving), automated remediation/self-healing (auto-restart, auto-rollback), and clear runbooks/dashboards (Grafana) for on-call engineers.

### Q36. Prometheus vs Grafana — what does each actually do?
- **Prometheus**: metrics collection & storage system + time-series DB, uses a pull model (scrapes metrics endpoints), has its own query language (PromQL), and built-in alerting rules.
- **Grafana**: visualization/dashboarding layer — connects to Prometheus (and other sources) to build dashboards and alert views. They're complementary, not competitors.

### Q37. What's the difference between predictive alerting and traditional threshold alerting?
Threshold alerting fires *after* a metric crosses a fixed line (reactive). Predictive alerting uses forecasting/anomaly detection on the metric's trend to flag issues *before* they breach critical thresholds — giving lead time for pre-emptive action (matches your resume's "predict and pre-empt system failures").

---

# SECTION 6: SYSTEM DESIGN & FULL-STACK

### Q38. REST API design principles.
Resource-based URLs (`/builds/{id}`, not `/getBuild`), correct HTTP verbs (GET/POST/PUT/DELETE), statelessness, proper status codes, versioning (`/v1/...`), pagination for large lists, and idempotency for PUT/DELETE.

### Q39. SQL vs NoSQL — when do you pick which?
- **SQL** (PostgreSQL): structured schema, relational integrity, ACID transactions — good for transactional data with clear relationships (e.g., turf bookings, payments).
- **NoSQL** (MongoDB): flexible/schema-less, good for unstructured or fast-evolving data (e.g., changelog metadata, build logs) and horizontal scaling.

### Q40. How do you achieve sub-second latency serving an ML model in production?
Model optimization (quantization, ONNX conversion, smaller/distilled models), caching frequent predictions, async/non-blocking API design (so it doesn't block the CI/CD pipeline — matches your "non-blocking, real-time decisions" bullet), batching requests where possible, and keeping the model loaded in memory (avoid cold-start reload per request) rather than reloading from disk each call.

### Q41. Microservices — pros/cons vs monolith?
**Pros**: independent scaling/deployment, technology flexibility per service, fault isolation. **Cons**: distributed system complexity (network calls, eventual consistency, harder debugging — which is exactly why observability/tracing tooling like yours matters), operational overhead.

### Q42. Explain a caching strategy you might use for a recommendation or forecasting API.
Cache-aside pattern: check cache first (Redis) → on miss, compute/query DB → store in cache with TTL. For recommendations, cache per-user results with a TTL matched to how often behavior data updates, invalidate on significant new interaction events.

---

# SECTION 7: BEHAVIORAL / PROJECT-SPECIFIC — LIKELY DEEP-DIVE QUESTIONS

These map directly to your resume bullets — practice concrete, metric-driven STAR answers (Situation → Task → Action → Result).

1. **"Walk me through your Predictive Build Optimization system end to end."**
   Be ready to explain: what features you engineered, why RF+XGBoost, how you validated (train/test split strategy — probably time-based given code evolves), how the model integrates non-blockingly into Jenkins (async call, doesn't hold up the pipeline, fallback if the model is unavailable), and how the 90% rebuild reduction / 85% .HEX-impact detection were measured.

2. **"How did you get 94% retrieval precision in your RAG system, and how would you improve it further?"**
   Discuss: golden eval dataset construction, chunking strategy tuning, embedding model choice, possibly hybrid search, and re-ranking (a second-stage model that re-scores top-k retrieved chunks for finer relevance — common way to push precision higher).

3. **"Why LangGraph for a 21-subtool automotive toolchain rather than one big prompt?"**
   Complexity/branching logic, maintainability, ability to add new subtools as new graph nodes without rewriting the whole flow, and debuggability (can inspect state at each node).

4. **"How do you know your AIOps anomaly detection isn't just noisy — how did you validate/tune it?"**
   Discuss precision/recall tradeoff of alerts (alert fatigue is a real production risk), how thresholds were tuned against historical known-incidents, and the 35% MTTR reduction measurement methodology (comparing average resolution times before/after deployment).

5. **"Tell me about a time a model underperformed in production. What did you do?"**
   Have a real (or realistic, from your systems) story ready: detection (drift/metric drop) → diagnosis → fix (retrain, feature fix, threshold adjustment) → prevention (added monitoring/alerting for next time).

6. **"How do you decide between building vs using an existing tool/library?"**
   Given your heavy framework usage (LangChain, MLflow, Prometheus) — be ready to justify build-vs-buy trade-offs: speed of delivery, maintenance burden, team familiarity, vendor lock-in risk.

---

# SECTION 8: ABBREVIATIONS & ACRONYMS GLOSSARY
### (know these cold — interviewers assume fluency with the shorthand)

**Machine Learning & Stats**
- **ML** — Machine Learning
- **DL** — Deep Learning
- **AI** — Artificial Intelligence
- **NLP** — Natural Language Processing
- **CV** — Computer Vision (also, confusingly, "Cross-Validation" — context matters)
- **CNN** — Convolutional Neural Network (image/spatial data)
- **RNN** — Recurrent Neural Network (sequential data)
- **LSTM** — Long Short-Term Memory (RNN variant that handles long-range dependencies via gating)
- **SVM** — Support Vector Machine
- **KNN** — K-Nearest Neighbors
- **PCA** — Principal Component Analysis (dimensionality reduction)
- **SGD** — Stochastic Gradient Descent
- **TP / FP / TN / FN** — True Positive / False Positive / True Negative / False Negative
- **AUC** — Area Under the Curve
- **ROC** — Receiver Operating Characteristic (curve of TPR vs FPR across thresholds)
- **PR curve** — Precision-Recall curve
- **KS test** — Kolmogorov-Smirnov test (used to detect distribution/data drift)
- **PSI** — Population Stability Index (drift detection metric)
- **SMOTE** — Synthetic Minority Oversampling Technique (handles class imbalance)
- **CGPA** — Cumulative Grade Point Average *(not technical — just common on resumes)*

**GenAI / LLM**
- **LLM** — Large Language Model
- **GenAI** — Generative Artificial Intelligence
- **RAG** — Retrieval-Augmented Generation
- **NER** — Named Entity Recognition
- **RAGAS** — RAG Assessment (a popular open-source framework specifically for evaluating RAG pipelines — faithfulness, answer relevance, context precision/recall)
- **CoT** — Chain of Thought (prompting technique)
- **ANN** — Approximate Nearest Neighbor (search, used in vector DBs) — *not* to be confused with Artificial Neural Network, also abbreviated ANN; context disambiguates
- **HNSW** — Hierarchical Navigable Small World (graph-based ANN index algorithm, used in FAISS/Pinecone)
- **IVF** — Inverted File Index (another ANN indexing method in FAISS)
- **RLHF** — Reinforcement Learning from Human Feedback (used to align LLMs to human preferences post pre-training)
- **SFT** — Supervised Fine-Tuning
- **LoRA** — Low-Rank Adaptation (a parameter-efficient fine-tuning technique — freezes the base model, trains small low-rank adapter matrices instead of all weights)
- **PEFT** — Parameter-Efficient Fine-Tuning (umbrella term, LoRA is one method under it)
- **MCP** — Model Context Protocol (a standard for connecting LLMs/agents to external tools and data sources)
- **API** — Application Programming Interface
- **JSON** — JavaScript Object Notation
- **RPM / TPM** — Requests Per Minute / Tokens Per Minute (LLM API rate-limit units)

**RAG / Retrieval Evaluation Metrics**
- **P@K** — Precision at K
- **R@K** — Recall at K
- **MRR** — Mean Reciprocal Rank
- **NDCG** — Normalized Discounted Cumulative Gain
- **DCG** — Discounted Cumulative Gain (the un-normalized version of NDCG)
- **MAP** — Mean Average Precision (averages precision at each point a relevant item is found, then averages across queries — a stricter ranking-aware cousin of Precision@K)

**MLOps**
- **CI/CD** — Continuous Integration / Continuous Deployment (or Delivery)
- **CT** — Continuous Training
- **MLOps** — Machine Learning Operations
- **DevOps** — Development Operations
- **ML lifecycle** stages you should be able to name in order: **Ingest → Validate → Feature Engineer → Train → Evaluate → Register → Deploy → Monitor → Retrain**

**AIOps / Observability**
- **AIOps** — Artificial Intelligence for IT Operations
- **RCA** — Root Cause Analysis
- **MTTR** — Mean Time To Resolution (or Repair/Recovery, depending on org convention)
- **MTTD** — Mean Time To Detect (often paired with MTTR — how long until you *notice* an issue vs how long to *fix* it)
- **SLA** — Service Level Agreement (external commitment, e.g., to a customer)
- **SLO** — Service Level Objective (internal target, usually a component of an SLA)
- **SLI** — Service Level Indicator (the actual measured metric, e.g., "99.95% uptime measured over 30 days")
- **KPI** — Key Performance Indicator

**Databases / Infra**
- **SQL** — Structured Query Language
- **NoSQL** — "Not only SQL" — non-relational databases
- **CRUD** — Create, Read, Update, Delete (basic data operations)
- **REST** — Representational State Transfer (API architectural style)
- **ACID** — Atomicity, Consistency, Isolation, Durability (relational DB transaction guarantees)
- **CAP theorem** — Consistency, Availability, Partition tolerance (a distributed system can only fully guarantee 2 of the 3)
- **ORM** — Object-Relational Mapping
- **IoT** — Internet of Things

**General Engineering**
- **CGPA** *(see above)*
- **UI/UX** — User Interface / User Experience
- **QA** — Quality Assurance
- **CI** — Continuous Integration *(also seen standalone, separate from CI/CD)*

---

# QUICK-FIRE RAPID REVIEW (rehearse in under 30 seconds each)

- **L1 vs L2 regularization**: L1 (Lasso) can zero out coefficients → feature selection; L2 (Ridge) shrinks all coefficients smoothly, handles multicollinearity better.
- **Cross-validation**: k-fold splits data into k parts, trains on k-1, tests on 1, rotates — gives a more robust performance estimate than a single split.
- **Gradient Descent**: iteratively updates parameters in the direction that reduces loss, step size = learning rate. Variants: SGD, mini-batch, Adam (adaptive learning rates + momentum).
- **Class imbalance handling**: resampling (SMOTE, undersampling), class weights in loss function, threshold tuning, using PR-AUC instead of accuracy.
- **A/B testing**: randomly split users into control/treatment, compare a metric, check statistical significance before rolling out.
- **Idempotency**: an operation that produces the same result no matter how many times it's applied — critical for retryable API calls (e.g., payment/booking systems like your turf platform).
- **Docker vs Kubernetes**: Docker packages an app + dependencies into a container; Kubernetes orchestrates many containers across machines (scaling, self-healing, load balancing, rolling deployments).

---

**Tip**: For every answer, anchor it with a number from your resume (70%, 90%, 94%, 99.9%, 35%, 40%) — interviewers remember quantified impact far more than generic explanations. Good luck!
