# HealthVision AI — Synthetic Data & Knowledge Pack
**Generate. Localize. Validate. Understand.** | Version 1.0

A starter data corpus for healthcare image generation, context-aware localization, visual assurance, image-grounded QA and a repeatable Track 2 visual-task factory.

## Contents
- 00 Project overview, scope, architecture and data dictionary
- 01 Knowledge base: market scope notes, synthetic brand guide, visual references and localization guide
- 02 Reusable agent skills
- 03 Rule catalogue, severity definitions and applicability matrix
- 04 Image briefs, scene specifications, prompt templates and controlled defects
- 05 Market-language matrix, localization pairs and invariant matrix
- 06 Benchmark image manifest, image-grounded QA and validation protocol
- 07 Report and simulated human-review handoff templates
- 08 Public-source register and legal-scope notes
- 09 YAML configuration

## Boundaries
All brands, people, organizations, IDs, scenes and example data are synthetic. No real patient data or proprietary company information is included. Fictional brand names are not trademark-cleared. Public legal references are not legal advice. The system flags potential issues; it does not certify medical accuracy, legal compliance or regulatory approval. Human review is final.


## v1.1 image integration and validation
- Six rendered PNGs have been integrated under `06_Benchmark_Dataset/images/`.
- `image_manifest.csv` now contains relative image paths and visual validation notes.
- `question_answer_dataset.csv` contains corrected observed answers and row-level validation statuses.
- `visual_validation_results.csv` records image-level observations and limitations.
- `ground_truth_observed.jsonl` contains machine-readable provisional observed answers.
- All six images are only partially validated as a benchmark set; several visual/specification mismatches and answer-leakage annotations remain. Do not treat this release as a final benchmark freeze.


## v1.2 renderer integration
- Six deterministic Pillow-rendered images are integrated under `06_Benchmark_Dataset/images/`.
- `render_manifest.json`, `visual_validation_results.csv`, and `ground_truth.jsonl` are included.
- All 24 Q&A rows passed internal visual review; independent blind annotation remains pending.
