# RxQuill - HealthVision AI

**Agentic Healthcare Image Generation, Understanding and Pre-Review Quality Assurance**

RxQuill is a multimodal AI prototype designed to support healthcare image generation and visual quality assurance through an integrated agentic workflow.

It combines image generation, image understanding, image-grounded question answering, visual inspection, localization, benchmark evaluation and human review handoff.

The platform aims to identify potential visual and content-quality issues before healthcare communication assets proceed to human Medical, Legal and Regulatory (MLR) review.

> RxQuill provides pre-review assistance. It does not replace human reviewers, clinical validation or regulatory approval.

## 1. Core Features

- **Intelligent Prompt Enhancement:** Uses an LLM/VLM-powered agent to improve image-generation prompts before rendering.
- **Healthcare Image Generation:** Generates images through ComfyUI using FLUX.2 Klein.
- **Image Understanding:** Analyzes generated images using Qwen3-VL-4B through Ollama.
- **Automatic Image-Grounded QA:** Generates questions and answers based on generated images.
- **Evidence-Based Responses:** Records visual evidence and uncertainty alongside generated answers.
- **Visual Inspection:** Uses specialized agents for medical visual, brand and text-related checks.
- **Image Localization:** Supports market and language localization workflows.
- **Localization Comparison:** Compares source and localized images to identify visual differences.
- **Benchmark Evaluation:** Evaluates image-understanding performance against a synthetic question-answer dataset.
- **Human Review Handoff:** Supports a review workflow for subsequent human verification.

## 2. System Architecture

RxQuill uses a unified LangGraph supervisor to coordinate specialized agents and services.

The supervisor maintains the conversation workflow and routes requests to the appropriate capabilities.

```text
                    Streamlit Interface
                           |
                    LangGraph Supervisor
                           |
             +-------------+-------------+
             |             |             |
          Generate       Inspect        Chat
             |             |             |
       Prompt Agent   Visual Agents   Understanding
             |             |             |
             +-------------+-------------+
                           |
                    Image Generation
                   ComfyUI / FLUX.2 Klein
                           |
                     Generated Image
                           |
             +-------------+-------------+
             |             |             |
          Image QA    Visual Checks   Comparison
             |             |             |
             +-------------+-------------+
                           |
                  Reports / CSV / Queue
                           |
                  Human Review Handoff
```

## 3. Technology Stack

| Component | Technology |
|---|---|
| User Interface | Streamlit |
| Agent Orchestration | LangGraph |
| Image Generation | ComfyUI |
| Image Generation Model | FLUX.2 Klein |
| Vision-Language Model | Qwen3-VL-4B |
| Local Model Runtime | Ollama |
| Image Processing | Pillow, OpenCV |
| Data Processing | Pandas, NumPy |
| Configuration | Python dotenv, YAML |
| Database | SQLite |
| Testing | Pytest |

## 4. Project Requirements

- Python 3.11+
- Ollama
- Qwen3-VL-4B model
- ComfyUI
- FLUX.2 Klein and its required supporting models
- Git

Image generation and VLM inference require their respective local services to be running.

## 5. Installation and Setup

### Step 1: Clone the repository

```bash
git clone https://github.com/omjay123/rxquill.git
cd rxquill
```

Replace the placeholder with the actual repository URL after publishing.

### Step 2: Create a virtual environment

```bash
python3 -m venv venv
source venv/bin/activate
```

### Step 3: Install dependencies

```bash
pip install -r requirements.txt
```

### Step 4: Configure environment variables

```bash
cp .env.example .env
```

Update `.env` if your local service URLs or model settings differ.

### Step 5: Start Ollama

```bash
ollama serve
```

In another terminal, ensure the model is available:

```bash
ollama pull qwen3-vl:4b
```

### Step 6: Start ComfyUI

Start your local ComfyUI installation and ensure the configured FLUX.2 Klein workflow and models are available.

### Step 7: Launch RxQuill

```bash
streamlit run app.py
```

Open the local Streamlit URL displayed in the terminal.

## 6. Image-Grounded Question Answering

One of RxQuill's key capabilities is automatic question-answer generation for generated images.

After image generation, the system analyzes the image and produces image-grounded question-answer records.

The generated CSV contains:

| Field | Description |
|---|---|
| image_id | Associated image identifier |
| question_id | Question identifier |
| question | Generated visual question |
| answer | Model-generated answer |
| visual_evidence | Visual evidence supporting the answer |
| uncertainty | Uncertainty information, when available |

Generated QA exports are stored under:

`data/generated/chat_qa/`

These records are model-generated outputs and should not automatically be treated as verified ground truth. Review them before public distribution.

## 7. Benchmark Evaluation

| Reference-required questions | 1 |

### Evaluation observations

RxQuill includes a six-image healthcare visual evaluation dataset containing 24 structured questions.

In the current preliminary evaluation using Qwen3-VL-4B:

- Questions evaluated: 23
- Answers matching the current expected answers: 21
- Answers not matching expected answers: 2
- Reference-dependent questions excluded: 1

The preliminary model-to-spec agreement was 21/23. This is an initial evaluation result. Individual question-level ground-truth verification will be done in the final product.

The evaluation identified challenges involving object counting and medical-equipment recognition. These findings help identify areas for improving visual reasoning, prompt design, model selection, and future evaluation.

The benchmark evaluation does not replace human review.

## 8. Running Tests

Run the complete test suite:

```bash
PYTHONPATH=src python -m pytest tests/ -v
```

Latest recorded project test result:

**146 tests passed.**

## 9. Responsible AI and Limitations

RxQuill is a prototype for healthcare visual-content assistance.

- Generated content can contain inaccuracies.
- Visual understanding models may overlook important details.
- Automated checks are not equivalent to regulatory review.
- Human verification remains necessary before publication.
- Synthetic benchmark performance should not be interpreted as real-world clinical performance.
- No automated MLR approval is claimed.

## 10. Current Project Scope

The current implementation focuses on:

- Healthcare image generation.
- Image understanding and conversation.
- Automatic image-grounded QA generation.
- Visual inspection.
- Prompt enhancement.
- Image localization and comparison.
- Synthetic benchmark evaluation.
- Human review handoff.

The current MVP generates images. Direct generation of complete posters, banners, PDFs, presentations and videos is outside the implemented scope.

## 11. Project Objective

RxQuill explores how agentic AI and multimodal vision-language models can support a more structured healthcare visual-content workflow.

Its goal is to connect image creation, image understanding, quality checks and human review within one coordinated system.
