# NCAAA Course Learning Outcomes (CLOs) & Bloom's Taxonomy Mapper

A reproducible, privacy-preserving **4-bit QLoRA fine-tuning pipeline** that maps bilingual (Arabic/English) university assessment items to **NCAAA Learning Domains** (*Knowledge and Understanding*, *Skills*, *Values*), **Course Learning Outcomes (CLOs)**, and **Bloom's Revised Taxonomy** cognitive levels.

## Research Motivation
Higher-education institutions in Saudi Arabia invest substantial faculty time preparing **NCAAA** accreditation and course reports. This repository investigates:
> *Can a 4-bit QLoRA-tuned 3B bilingual model (`Qwen2.5-3B-Instruct`), trained and served entirely on a single 12GB GPU for PDPL data privacy, outperform zero-shot base models on structured NCAAA CLO and Bloom's Taxonomy classification?*

## Key Features
- **NCAAA-Aligned Schema:** Strictly validated JSON output via `Pydantic` (`clo_id`, `ncaaa_domain`, `bloom_level`, `justification`).
- **Bilingual Support:** Handles both English and Arabic assessment items.
- **Institutional Privacy & PDPL Compliance:** Designed for air-gapped / local execution with zero external API calls; proprietary university exam banks remain strictly local and excluded from version control.
- **Reproducible Experiments:** Config-driven QLoRA training (`configs/qlora_r8.yaml`, `configs/qlora_r16.yaml`) with fixed seeds (`seed=42`) and `max_seq_length=1024`.
- **Academic Evaluation Harness:** Measures JSON Validity, CLO Exact Match, NCAAA Domain Accuracy, Bloom's Macro-F1, Inter-Rater Agreement (**Cohen's $\kappa$**), and per-item inference latency.
- **Faculty Demo UI:** Local Gradio app (`src/app.py`) for interactive accreditation mapping.

## Dataset Overview & Data Governance
To protect institutional examination integrity and comply with Saudi PDPL / university data governance policies, **raw and processed institutional assessment files (`data/train.jsonl`, `data/test.jsonl`) are not included in this public repository**.

The benchmark results reported below were conducted on an internal dataset of **269 unique, SHA-256 deduplicated academic assessment items** (exams, quizzes, assignments, and project rubrics) aligned to PSU CCIS / NCAAA course specifications across six undergraduate computer science courses, stratified 80/20 into **`data/train.jsonl` (213 samples)** and **`data/test.jsonl` (56 samples)** with zero train/test leakage:

| Course Code | Course Title | Total (`269`) | Train (`213`) | Test (`56`) |
| :--- | :--- | :---: | :---: | :---: |
| **CS330** | Introduction to Operating Systems | 97 | 77 | 20 |
| **CS101** | Computer Programming I (Java) | 74 | 59 | 15 |
| **CS311** | Design and Analysis of Algorithms | 54 | 43 | 11 |
| **CS340** | Introduction to Database Systems | 29 | 24 | 5 |
| **CS102** | Computer Programming II (Advanced Java) | 12 | 8 | 4 |
| **CS202** | Computer Applications for Business | 3 | 2 | 1 |

- **NCAAA Learning Domains:** *Skills* (`163`: 129 train / 34 test), *Knowledge and Understanding* (`99`: 79 train / 20 test), *Values* (`7`: 5 train / 2 test).
- **Bloom's Revised Taxonomy Levels:** *Apply* (`89`: 73 train / 16 test), *Remember* (`48`: 35 train / 13 test), *Understand* (`47`: 38 train / 9 test), *Create* (`43`: 37 train / 6 test), *Analyze* (`30`: 21 train / 9 test), *Evaluate* (`12`: 9 train / 3 test).

### Expected Local Dataset Format (`ChatML JSONL`)
To run the pipeline on your own institutional course specifications and assessment items, place your locally prepared `data/train.jsonl` and `data/test.jsonl` files using the following one-record-per-line structure:

{
  "messages": [
    {
      "role": "system",
      "content": "You are an expert academic accreditation specialist for Saudi higher education (NCAAA / ETEC framework)..."
    },
    {
      "role": "user",
      "content": "Course: <CODE> — <TITLE>\n\nCourse Learning Outcomes (CLOs):\n- CLO1: ...\n\nAssessment Item:\n<QUESTION_TEXT>\n\nMap this assessment item to its primary CLO, NCAAA learning domain, and Bloom's Taxonomy level."
    },
    {
      "role": "assistant",
      "content": "{\"clo_id\": \"CLO1\", \"ncaaa_domain\": \"Knowledge and Understanding\", \"bloom_level\": \"Understand\", \"justification\": \"...\"}"
    }
  ]
}
## Quickstart

### 1. Install Dependencies
```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Evaluate the Zero-Shot Base Model
```bash
python src/evaluate.py --base_model Qwen/Qwen2.5-3B-Instruct --test_file data/test.jsonl
```

### 3. Run QLoRA Fine-Tuning ($r=8$ and $r=16$)
```bash
python src/train_qlora.py --config configs/qlora_r8.yaml
python src/train_qlora.py --config configs/qlora_r16.yaml
```

### 4. Evaluate the Fine-Tuned Adapter
```bash
python src/evaluate.py \
  --base_model Qwen/Qwen2.5-3B-Instruct \
  --adapter_path outputs/qwen2.5-3b-ncaaa-r8 \
  --test_file data/test.jsonl
```

### 5. Launch the Interactive Faculty App
```bash
python src/app.py --adapter_path outputs/qwen2.5-3b-ncaaa-r8
```
![NCAAA CLO Mapper Gradio Demo](assets/gradio_demo.png)

## Experimental Results (Template)
*Evaluated on the held-out 56-sample stratified test split (max_seq_length = 1024, 4-bit NF4 quantization with bfloat16 compute on an NVIDIA GeForce RTX 4080 Laptop GPU, 12 GB VRAM):*

| Model Variant | JSON Validity | CLO Exact Match | NCAAA Domain Acc | Bloom Macro-F1 | Cohen's $\kappa$ | Avg Latency |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Base `Qwen2.5-3B-Instruct` (Zero-Shot) | 92.9% | 46.4% | 60.7% | **0.305** | **0.291** | 3.37 s/q |
| **QLoRA Fine-Tuned ($r=8$)** | 98.2% | **66.1%** | **89.3%** | 0.363 | 0.396 | 4.59 s/q |
| QLoRA Fine-Tuned ($r=16$) | **100.0%** | 62.5% | 87.5% | 0.477 | 0.447 | **4.76 s/q** |

## Key Findings & Error Analysis
1. Schema & Domain Alignment: Fine-tuning eliminates malformed JSON outputs (reaching 100.0% validity at $r=16$) and lifts NCAAA domain classification by +28.6 percentage points (60.7% $\rightarrow$ 89.3% at $r=8$).
2. LoRA Rank Trade-Off ($r=8$ vs. $r=16$): Rank $r=8$ achieves the highest course-specific CLO Exact Match (66.1%) and NCAAA Domain Accuracy (89.3%) by resisting overfitting on smaller course strata (CS102, CS202), whereas higher adapter capacity at $r=16$ substantially improves fine-grained cognitive-level discrimination across all six Bloom's Taxonomy tiers (Macro-F1 0.477, Cohen's $\kappa$ 0.447).
3. Residual Error Modes: Remaining misclassifications concentrate on adjacent cognitive boundaries—most notably distinguishing Understand vs. Apply on code-tracing questions, Analyze vs. Evaluate on algorithm trade-off prompts, and low-support Values project rubrics (7 total instances).

## Classroom & Research Extensions
This repository is structured to serve as a graduate/senior-level lab module. Students can extend it by:
1. Expanding rank ablations ($r \in \{4, 8, 16, 32\}$) and learning-rate schedules across additional courses.
2. Comparing Qwen2.5-3B-Instruct against Arabic-native backbones such as ALLaM-7B-Instruct.
3. Adding DPO preference tuning to improve pedagogical justification clarity for faculty accreditation reviewers.