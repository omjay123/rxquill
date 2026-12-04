# Logical agent architecture

```text
User / Evaluator
      |
Orchestrator (LangGraph)
      |-----------------------|
Image Generation Agent   Image Intake
      |                       |
Localization Agent       OCR + Vision Inspection
      |                       |
Knowledge Retrieval (Qdrant) + Deterministic Rule Engine
      |
Evidence & Report Agent
      |
Conversational Image QA Agent
      |
Benchmark Evaluation Agent
      |
Mock Human Review Handoff Agent
```

Recommended stack: LangGraph orchestration; Qdrant for scoped reference retrieval; deterministic Python rule engine; OCR for text and boxes; VLM for semantic scene interpretation; pluggable image generator; SQLite/JSONL for run logs. Do not let the same model generate, validate and grade its own benchmark image. The answer key must be independent.
