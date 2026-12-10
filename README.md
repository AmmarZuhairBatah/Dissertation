# Optimising LLM Outputs: A Mixed-Methods Study of Prompt Engineering

Honours dissertation, BSc (Hons) Computer Systems, Heriot-Watt University Dubai (Nov 2025 to Apr 2026).

An automated Python pipeline that benchmarks **zero-shot**, **few-shot** and **chain-of-thought** prompting on the **GSM8K** maths dataset using **Llama-3.1-8B** (via the Groq API), backed by a 12-participant human evaluation.

**Headline result:** few-shot prompting scored best (**30%** vs 23% zero-shot and 24% chain-of-thought), and the answer-extraction method affected measured accuracy as much as the prompt did.

![GSM8K accuracy by prompt type](results/accuracy-chart.png)

## Problem

Prompt technique is often treated as the main lever for LLM accuracy. This project measures how much three common techniques actually change results on a small, fast 8B model, and whether people judge the outputs the same way an automated score does.

## Data

- **GSM8K** (grade-school maths word problems), first 100 questions of the test split, loaded with Hugging Face `datasets` (`openai/gsm8k`).
- **Human evaluation:** an online survey where 12 participants (5 CS students, 4 other students, 3 non-students) rated anonymised responses from 1 to 5 on clarity, relevance, helpfulness and low bias.

## Approach

1. `benchmark.py` sends each question with each prompt style to `llama-3.1-8b-instant` (temperature 0, max 300 tokens, up to 3 retries): **300 API calls** in total.
2. Prompt styles:
   - **Zero-shot:** the question only.
   - **Few-shot:** two worked examples, then the question.
   - **Chain-of-thought:** the question plus "think through this step by step".
3. A regex (`extract_number`) pulls a final number from each response and compares it with the ground truth.
4. Accuracy, average latency and average tokens are saved per prompt type.
5. Survey ratings are averaged per prompt type and compared with the automated scores.

## Results

### Automated benchmark (GSM8K, n = 100 per prompt type)

| Prompt | Accuracy | Correct | Avg latency (s) | Avg tokens |
|---|---|---|---|---|
| Zero-shot | 23% | 23/100 | 2.95 | 266.12 |
| **Few-shot** | **30%** | **30/100** | 3.93 | 404.11 |
| Chain-of-thought | 24% | 24/100 | 2.79 | 328.12 |

### Human evaluation (mean rating, 1 to 5, 12 participants)

| Prompt | Clarity | Relevance | Helpfulness | Low bias |
|---|---|---|---|---|
| Zero-shot | 3.1 | 3.2 | 2.9 | 3.5 |
| **Few-shot** | **3.9** | **4.2** | **3.8** | **3.9** |
| Chain-of-thought | 3.3 | 3.4 | 3.2 | 3.5 |

![Human ratings by prompt type](results/human-ratings-chart.png)

### Key findings

- **Few-shot won on both measures.** It had the highest accuracy and the highest human ratings in every category, at the cost of the most tokens and the highest latency.
- **Chain-of-thought was under-measured.** The regex often grabbed an intermediate number from the reasoning (for example "9" from "9 x $2 = $18") instead of the final answer, so its 24% understates its real accuracy.
- **Evaluation method matters as much as the prompt.** How the answer is extracted changed the ranking almost as much as the prompt style did.
- **Small-model behaviour differs from published large-model results.** Chain-of-thought is widely reported to help very large models; on this 8B model it did not beat few-shot.

## Practical guidelines

- For small models, start with **few-shot** prompts that show the exact answer format you want.
- If you use chain-of-thought, ask for the final answer in a fixed format (for example `Final answer: <number>`) and extract only that.
- Always check a sample of responses by hand before trusting an automated accuracy score.

## Limitations

- One model (Llama-3.1-8B) and one dataset (GSM8K), 100 questions per prompt type.
- TruthfulQA is in the script but was not run successfully (the loader asks for a `validation` split; the dataset only has `train`), so it is not in the results.
- Regex answer extraction misreads some responses, especially chain-of-thought.
- Small human sample (12 participants against a target of 15 to 20).

## Tools

Python, Groq API (`llama-3.1-8b-instant`), Hugging Face `datasets`, CSV, Microsoft Forms, matplotlib (charts).

## How to run

Needs Python 3.10+ and a free Groq API key from https://console.groq.com/keys.

```powershell
git clone https://github.com/AmmarZuhairBatah/Dissertation.git
cd Dissertation
pip install -r requirements.txt
$env:GROQ_API_KEY = "paste-your-key-here"
python benchmark.py
```

Results are written to `results/detailed_results.csv` and `results/summary_results.csv`. The API key is read from the `GROQ_API_KEY` environment variable and is never stored in the code.

## Repository contents

| Path | What it is |
|---|---|
| `benchmark.py` | The benchmark pipeline |
| `requirements.txt` | Python dependencies |
| `results/` | Charts used in this README |
| `d3/Data result sheets/` | Raw outputs: `detailed_results.csv` (300 responses), `summary_results.csv`, `survey_responses.csv` |
| `d3/Image captures/` | Screenshots of the run and results |
| `Dissertation - D1.pdf` | Project proposal (original plan) |
| `Dissertation - D3.pdf` | Final dissertation. Chapters 6 to 8 describe the work as it was carried out. |

## Author

**Ammar Zuhair** · [Portfolio](https://ammarzuhairbatah.github.io) · [GitHub](https://github.com/AmmarZuhairBatah) · [LinkedIn](https://www.linkedin.com/in/ammar-zuhair-b37878380)
