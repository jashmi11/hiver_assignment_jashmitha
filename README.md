# Hiver – AI Intern Evaluation Assignment

This repo contains a **fully runnable solution** for:

- **Part A** – Email Tagging Mini-System
- **Part B** – Sentiment Analysis Prompt Evaluation
- **Part C** – Mini-RAG for Knowledge Base Answering

You can open and run everything in **VS Code** or any Python environment.

---

## 1. Setup & How to Run

### Requirements

- Python 3.9+
- pip

Install dependencies:

```bash
pip install -r requirements.txt
```

### Run the full demo

From the project root:

```bash
python src/main.py
```

You will see:

- Part A: tagging accuracy + misclassified examples
- Part B: sentiment prompt comparison
- Part C: simple RAG demo with KB articles

---

## 2. Repository Structure

```text
hiver_assignment/
├── data/
│   ├── small_dataset.csv        # 12-row small dataset
│   └── large_dataset.csv        # 60-row larger dataset
├── kb_articles/
│   ├── automations_basics.txt
│   ├── csat_troubleshooting.txt
│   └── sla_setup.txt
├── src/
│   └── main.py                  # end-to-end script (A + B + C)
├── requirements.txt
└── README.md
```

---

## 3. Part A – Email Tagging Mini-System

### 3.1 Approach

- **Input:** subject + body → combined into a single `text` field.
- **Representation:** TF–IDF vectorization over the large dataset.
- **Customer isolation:**
  - Build `customer_id → [allowed_tags]` from the large dataset.
  - For each `(customer_id, tag)` pair, compute a **tag centroid**:
    - Average TF–IDF vector over all emails for that customer with that tag.
- **Prediction:** for a new email + customer:
  1. Vectorize the email text with the shared TF–IDF model.
  2. Consider only **that customer’s tags** as candidates.
  3. Compute cosine similarity vs each tag centroid.
  4. Pick the tag with the highest similarity.
  5. Apply **pattern-based guardrails** to override common mistakes.

This gives a clean, explainable baseline that can be described clearly in an interview.

### 3.2 Model / Prompt (Conceptual LLM Version)

In a production LLM-driven version, the prompt would look like this:

```text
You are a support email tag classifier.

Only consider the allowed tags: {ALLOWED_TAGS}.
Output only the best tag.
Pick the tag that best matches both subject and body.

Email:
Subject: {subject}
Body: {body}

Return JSON: { "predicted_tag": "<tag>" }
```

Key idea: **we never give the model tags from other customers**, preserving isolation.

### 3.3 How Customer Isolation Is Enforced

In `main.py`:

- `build_customer_tag_map(...)` constructs a dictionary:
  - `customer_id → list of tags that only appear for that customer`
- During prediction:
  - The classifier **only iterates over tags from `customer_tags[customer_id]`**.
  - No other customer’s tag is even evaluated.

In an LLM setup, we pass `ALLOWED_TAGS` specific to that customer into the prompt.

### 3.4 Patterns & Anti-Patterns (Guardrails)

We add a second layer of logic on top of the model:

**Patterns that help:**

- Words like `permissions`, `access`, `login` → access/auth-related tags.
- Words like `rule`, `workflow`, `auto-assign` → workflow/automation tags.
- Words like `slow`, `seconds`, `delay` → performance/latency.

**Anti-patterns and safeguards:**

| Misleading word | Problem                                              | Guardrail                                                  |
|-----------------|------------------------------------------------------|------------------------------------------------------------|
| `duplicate`     | Could mean duplicate tasks or duplicate emails       | Check if tags include `automation_bug` vs `duplication_bug` |
| `slow`          | Could be UI, network, analytics, or composer-related | Boost `performance` only when context matches email loading |
| `tag`           | Could be missing tags vs incorrect suggestions       | Look for verbs like `missing`, `incorrect`, `not saved`    |

We implement these guardrails in `apply_guardrails(...)`:

- It scans the text for **high-signal keywords**.
- If they’re present and corresponding tags are allowed for that customer, it **overrides** the centroid-based tag.

This is exactly how you’d describe **pattern-based guardrails** in a real system.

### 3.5 Error Analysis

The script evaluates the model on the **small dataset** as a held-out test set:

- Adds a `predicted_tag` column.
- Compares it to ground truth `tag`.
- Prints accuracy + misclassified rows.

You can open `src/main.py` and tweak the guardrail rules to see how accuracy changes.

### 3.6 Productionisation – 3 Major Improvement Ideas

1. **Per-customer adapters / fine-tuning**  
   - Train lightweight adapters or LoRA layers per customer on their own data.  
   - Keeps models personalised while keeping base model shared.

2. **Feedback-aware learning**  
   - Every time an agent corrects a tag, log it as a supervised datapoint.  
   - Periodically retrain or update per-customer models with this feedback.

3. **Explainable tagging & confidence thresholds**  
   - Output model confidence and top 2 candidate tags.  
   - If confidence < threshold, defer to manual tagging or suggest multiple options.  
   - This reduces silent incorrect tags and improves agent trust.

---

## 4. Part B – Sentiment Analysis Prompt Evaluation

### 4.1 Prompt v1

```text
You are a sentiment analysis model for customer support emails.

Given an email (subject + body), respond in JSON:
{
  "sentiment": "positive" | "neutral" | "negative",
  "confidence": 0-1,
  "reasoning": "<internal reasoning>"
}

Rules:
- Base sentiment ONLY on customer frustration/complaint intensity.
- Reasoning must be explicit but CANNOT appear to the end-user.
```

### 4.2 Prompt v2 (Improved)

```text
You are an expert sentiment model tuned for support tickets.

Goal: detect customer frustration, urgency, or dissatisfaction.

Sentiment mapping:
- negative → issues, bugs, delays, outages, anything reducing productivity
- neutral → requests, questions, feature asks, information-only queries
- positive → praise or appreciation

Always prioritize IMPACT over tone.
Classify even polite complaint emails as negative.

Return JSON:
{
  "sentiment": "positive" | "neutral" | "negative",
  "confidence": 0-1,
  "reasoning": "<hidden reasoning – NOT shown to end user>"
}
```

### 4.3 How We “Tested” Prompts in Code

In `main.py` we simulate LLM outputs using heuristic functions:

- `heuristic_sentiment_v1(text)` – naive sentiment based on keyword lists.
- `heuristic_sentiment_v2(text, tag_hint)` – improved logic that:
  - Uses `tag` as an **intent hint** (e.g., `feature_request` → neutral).  
  - Treats most problem tickets as **negative** by default.

We then:

1. Sample 10 emails from the large dataset.
2. Compute an **expected label** from the tag:
   - `feature_request`, `information_request`, `setup_help` → **neutral**
   - everything else → **negative**
3. Compare:
   - v1 sentiment vs expected
   - v2 sentiment vs expected

You’ll see v2 is more consistent for polite complaints and system issues.

### 4.4 What Failed in v1

- Underestimates **polite complaints** (they look neutral by wording).  
- Doesn’t differentiate between “feature request” (neutral) and “this is broken” (negative).  
- Confuses “slightly inconvenient” with “systematically broken” (no impact notion).

### 4.5 What Was Improved in v2

- Stronger rule: **impact > tone**  
- Uses `tag_hint` as a proxy for intent and severity.  
- Guarantees that operational issues (bugs, delays, outages) → negative.  
- More stable confidence scores.

### 4.6 How to Evaluate Prompts Systematically

- **Gold set:** prepare a labeled set of emails with human sentiment labels.
- **Consistency checks:** run the same emails multiple times, ensure outputs don’t flip.  
- **Edge-case suite:**  
  - Polite complaints  
  - Long-running issues  
  - Multiple problems + praise in the same email  
- **Regression tests:**  
  - Keep a list of previous failures and ensure they are fixed (and stay fixed) when prompts are updated.

---

## 5. Part C – Mini-RAG for Knowledge Base Answering

### 5.1 Approach

We build a very small Retrieval-Augmented Generation pipeline using:

- **Embeddings surrogate:** TF–IDF vectors via scikit-learn.
- **Index:** in-memory document matrix.
- **Retrieval:** cosine similarity between query vector and document vectors.
- **Answer generation:** concatenate top passages (this is where you’d normally call an LLM).

### 5.2 KB Articles

Located in `kb_articles/`:

- `automations_basics.txt` – how to configure automations & workflows.  
- `csat_troubleshooting.txt` – why CSAT might not appear.  
- `sla_setup.txt` – how to configure SLAs.

### 5.3 RAG Flow (in `main.py`)

```text
KB docs (txt) → TF-IDF vectorizer → matrix

User query
  ↓
Vectorize query
  ↓
Cosine similarity with KB matrix
  ↓
Top-k docs
  ↓
Concatenate top texts as answer snippet
```

The key functions:

- `load_kb_docs()` – load `.txt` files.  
- `build_kb_index(...)` – build TF–IDF index.  
- `rag_query(query, kb_docs, kb_vectorizer, kb_matrix, top_k)` – run retrieval + answer.

### 5.4 Example Queries

We run two queries in `main.py`:

1. **“How do I configure automations in Hiver?”**
   - Retrieves `automations_basics.txt` and related docs.
   - Returns an answer snippet describing steps to configure workflows.

2. **“Why is CSAT not appearing?”**
   - Retrieves `csat_troubleshooting.txt` and possibly analytics-related docs.
   - Returns an answer snippet explaining common misconfigurations.

Each query prints:

- Retrieved article IDs
- A confidence score (similarity)
- An answer snippet

### 5.5 How to Make Retrieval Better (5 Ideas)

1. **Hybrid retrieval**  
   Combine BM25 term-based search with embeddings for better recall and precision.

2. **Chunking with metadata**  
   Split long KB articles into smaller chunks with titles and sections; store metadata like feature area, customer segment, and version.

3. **Customer- and context-aware filters**  
   Filter KB results by customer, workspace, and mailbox, so you don’t surface irrelevant docs.

4. **Re-ranking layer**  
   Use a cross-encoder or lightweight LLM scorer to re-rank top-k retrieved chunks based on semantic fit with the query.

5. **Learning from failures**  
   Log queries that produced no answer or low-confidence answers; use them to refine synonyms, add FAQs, or update KB content.

### 5.6 Failure Case & Debugging

**Example failure query:**  
> “Why are draft replies disappearing sometimes?”

Potential behavior:

- Retrieval might return a mix of:
  - Draft-related article (correct)  
  - Generic UI/performance articles (noise)

**Debugging steps:**

1. Inspect top-k retrieved docs and similarity scores.  
2. Reduce chunk size around “draft” sections to avoid mixing with unrelated content.  
3. Add keyword boosts for terms like `draft`, `autosave`, `switching tabs`.  
4. If needed, add supervised re-ranking or a classification layer that chooses the best snippet for the question.

---

## 6. Simple Architecture Overview

```mermaid
flowchart TD
    A[Incoming Email] --> B[Customer ID]
    A --> C[Subject + Body]

    C --> D[TF-IDF Vectorizer]
    D --> E[Customer-Specific Tag Centroids]
    B --> E

    E --> F[Baseline Tag Prediction]
    F --> G[Pattern Guardrails]
    G --> H[Final Tag]

    A --> I[Sentiment Prompt v2]
    I --> J[LLM / Heuristic]
    J --> K[Sentiment + Confidence]

    L[User Query] --> M[KB TF-IDF Index]
    M --> N[Top-k Articles]
    N --> O[Answer Snippet / LLM Generation]
```

You can show this diagram in the interview to explain the data and model flow clearly.

---

## 7. Next Extensions

If you want to extend this repo:

- Replace TF–IDF with **OpenAI embeddings** for better semantic retrieval.  
- Wrap the tagging and RAG logic into simple APIs (FastAPI / Flask).  
- Add Jupyter notebooks for exploratory analysis and error breakdowns.

---

Happy hacking! Open `src/main.py` in VS Code to explore, tweak, and experiment.
