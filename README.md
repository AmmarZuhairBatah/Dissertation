# Optimising LLM Outputs via Prompt Engineering

A mixed-methods study of prompt engineering techniques. Honours dissertation, BSc (Hons) Computer Systems, Heriot-Watt University Dubai (November 2025 to April 2026).

## Summary

On a small open model (Llama-3.1-8B), **few-shot prompting beat both zero-shot and chain-of-thought** on grade-school maths problems (30% vs 23% and 24% accuracy), and human raters scored few-shot answers highest on clarity, relevance and helpfulness. Chain-of-thought, which the literature reports as a large win on very large models, did not help here. Most of its deficit traced back to the automated answer-extraction step, which made the evaluation method itself a finding.

## Problem

Prompt engineering techniques such as few-shot examples and chain-of-thought are widely reported to improve language model output. Most of that evidence comes from very large models. This project asks which techniques actually work on a small, free-to-use open model, and whether human readers agree with automated accuracy scores.

## Data

- **GSM8K** ([openai/gsm8k](https://huggingface.co/datasets/openai/gsm8k), test split): grade-school maths word problems with numeric answers. The first 100 questions were used.
- **TruthfulQA** was part of the original plan and is included in the script, but the dataset loader failed during the experiment, so it is **not** in the reported results (see Limitations).

## Approach

- An automated Python pipeline (`benchmark.py`) sends each question to the model using three prompt strategies:
  - **Zero-shot:** the bare question
  - **Few-shot:** two worked examples before the question
  - **Chain-of-thought:** an instruction to think step by step
- **Model:** Llama-3.1-8B (`llama-3.1-8b-instant`) via the Groq API, temperature 0 for reproducibility, max 300 tokens, up to 3 retries per call.
- **Scale:** 300 API calls (100 questions x 3 prompt strategies).
- **Automated scoring:** a regular expression extracts the final number from each response and compares it with the ground truth. Accuracy, latency and token usage are logged per strategy.
- **Human evaluation:** an online survey (Microsoft Forms) in which 12 participants (5 computer science students, 4 students from other fields, 3 non-students) rated anonymised responses on a 1 to 5 scale for clarity, relevance, helpfulness and low bias.

## Results

### Automated benchmark (GSM8K, N = 100 per strategy)

| Prompt strategy | Accuracy | Correct | Avg latency (s) | Avg tokens |
|---|---|---|---|---|
| Zero-shot | 23% | 23 / 100 | 2.95 | 266.12 |
| Few-shot | **30%** | 30 / 100 | 3.93 | 404.11 |
| Chain-of-thought | 24% | 24 / 100 | 2.79 | 328.12 |

![Accuracy by prompt strategy](results/accuracy-chart.png)

### Human evaluation (12 participants, 1 to 5 scale)

| Prompt strategy | Clarity | Relevance | Helpfulness | Low bias |
|---|---|---|---|---|
| Zero-shot | 3.1 | 3.2 | 2.9 | 3.5 |
| Few-shot | **3.9** | **4.1** | **3.8** | **3.8** |
| Chain-of-thought | 3.4 | 3.5 | 3.2 | 3.6 |

![Human ratings by prompt strategy](results/human-ratings-chart.png)

## Key findings

1. **Few-shot was the most effective strategy for this model**, with the highest automated accuracy and the highest human ratings on every criterion.
2. **Chain-of-thought did not deliver the expected gains.** The 8B model produced long, verbose reasoning, and the regex often picked an intermediate calculation (for example "9" from "9 x $2 = $18") instead of the final answer. Its measured 24% therefore understates its real reasoning accuracy.
3. **How you evaluate matters as much as how you prompt.** Few-shot examples taught the model a strict output format, which made automated parsing easier and likely inflated its score relative to chain-of-thought.

## Practical guidelines

- Default to **few-shot prompting** when you need a strict, predictable output format such as a single number or JSON.
- Use **chain-of-thought with caution on models under about 10B parameters**: it adds verbosity that can break downstream parsing unless answer extraction is robust.
- **Prompt strategies are not model-agnostic.** A strategy validated on a large commercial model will not necessarily transfer to a smaller one without re-testing.

## Limitations

- **Answer extraction:** the regex parser misread many chain-of-thought answers. A secondary LLM call to extract the final answer would be a better approach.
- **Single dataset:** only GSM8K results are reported, so the findings apply to mathematical reasoning, not factual accuracy or hallucination. The TruthfulQA run failed on a dataset loading error.
- **Single model:** only Llama-3.1-8B was tested, so the findings may not transfer to larger or commercial models.
- **Small samples:** 100 questions per strategy and 12 survey participants, below the original target of 15 to 20. Treat the gaps as indicative, not definitive.

## Tech stack

Python, Groq API, Llama-3.1-8B, Hugging Face Datasets, Microsoft Forms

## How to run

1. Clone the repo: `git clone https://github.com/AmmarZuhairBatah/Dissertation`
2. Install the dependencies: `pip install -r requirements.txt`
3. Create a free API key at [console.groq.com/keys](https://console.groq.com/keys) and add it in the configuration section at the top of `benchmark.py`.
4. Run `python benchmark.py`. Results are saved to `results/detailed_results.csv` and `results/summary_results.csv`.

## Documents

- [Dissertation - D1 (proposal)](Dissertation%20-%20D1.pdf)
- [Dissertation - D3 (final report)](Dissertation%20-%20D3.pdf)

## Author

Ammar Zuhair Batah. [LinkedIn](https://www.linkedin.com/in/ammar-zuhair-b37878380) | [GitHub](https://github.com/AmmarZuhairBatah)
