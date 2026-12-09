# System Architecture

## 1. Overview

The system operates in shadow mode: every lead receives a fit score, while existing qualification and routing remain unchanged.

API and batch processing share the same scoring service.

```mermaid
flowchart TD
    A["Lead form / POST /score"] --> C
    B["Historical CSV / Batch"] --> C

    C["Shared scoring service<br/>Validation and preprocessing"]

    C --> D["Structured features"]
    C --> E["Need free text"]

    D --> F["Deterministic points"]

    E --> G["Regex classifier"]
    G --> H{"Unknown and non-empty?"}

    H -->|No| L["Need category"]
    H -->|Yes| I["Local PII redaction<br/>Regex + known entities + NER"]

    I --> J["Local Qwen2.5-3B"]
    I -->|Failure| K["Unknown fallback"]
    J -->|Success| L
    J -->|Failure| K
    K --> L

    F --> M["Weighted scoring<br/>Non-PRO cap"]
    L --> M

    M --> N["Score + Rationale + Version"]
    N --> O[("SQLite score store")]

    O --> P["API response / Batch output"]
    O --> Q["CRM synchronization"]

    Q --> R{"Associated CRM deal?"}
    R -->|No| S["Retain score locally"]
    R -->|Yes| T["Update Brevo deal attributes"]

    style M fill:#315B83,color:#fff
    style O fill:#315B83,color:#fff
    style T fill:#559C83,color:#fff
```

## 2. Scoring Service

| Component | Implementation |
|---|---|
| Interface | FastAPI `POST /score` |
| Validation | Pydantic |
| Structured scoring | Deterministic weighted rules |
| Text classification | Strict Hybrid |
| Semantic fallback | Qwen2.5-3B-Instruct, local zero-shot inference |
| Privacy preprocessing | Regex, known entity matching, local GLiNER (threshold 0.9) |
| Persistence | SQLite |
| Score version | `hybrid_v2` |

The LLM receives only redacted free text and returns a category. Numerical scoring and rationale generation remain rule-based.

The models are loaded once at startup. Rules-only mode is available for lightweight execution without GPU dependencies.

## 3. Persistence and CRM Synchronization

Every score is persisted with its lead ID, rationale, version, timestamp, and input snapshot.

CRM synchronization runs independently of scoring using a repeatable polling command.

| Condition | Action |
|---|---|
| Lead has no associated deal | Retain score in SQLite |
| Associated deal exists | Update Fit Score and Score Version |
| Score already synchronized | Skip update |
| Synchronization fails | Preserve the local score for a subsequent run |

The Source Lead ID attribute identifies deals across runs, preventing duplicate historical deal creation.

Historical CRM reconstruction contains 136 deals with the appropriate Won/Lost stages. Repeated seed and synchronization runs create no duplicates.

## 4. Failure Handling

| Failure | Behaviour |
|---|---|
| Missing inquiry | Unknown category |
| LLM or NER unavailable | Unknown fallback |
| Invalid request | Input validation error |
| CRM unavailable | Scoring and local persistence remain independent |

Fallback scores are identified by `hybrid_v2_fallback`.

If redaction fails, the original text is not forwarded to the LLM.

## 5. Validation Summary

| Requirement | Observed result |
|---|---:|
| Historical leads scored | 300/300 |
| Historical scores preserved | 300/300 |
| CRM deals synchronized | 136 |
| Duplicate deals on repeated runs | 0 |
| End-to-end P95 latency | 234 ms |
| Maximum measured latency | 245 ms |
| Responses within 2 seconds | 50/50 |
| Historical won recall at threshold 58 | 98.28% |
| Historical MRR coverage at threshold 58 | 99.22% |

## 6. Deployment Considerations

The prototype uses local inference, SQLite, and command-driven CRM synchronization. Production deployment would require access controls, data retention policies, automated synchronization scheduling, concurrency testing, inference deadlines, and model license verification.

The recommended threshold of 58 supports prioritization analysis only and does not change existing routing during shadow mode.