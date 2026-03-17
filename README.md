# Autonomous LLM Agents for Security Log Analysis

## Project Overview

This project implements an end-to-end pipeline that uses a large language model (GPT-4o) as an autonomous agent for anomaly detection in security-relevant system logs. Given a collection of raw log files from distributed systems (Apache Hadoop YARN and OpenStack Nova), the pipeline ingests and parses log lines, applies signal-aware filtering and chunking strategies to produce context windows that fit within the model's token budget, then sends each chunk to the LLM with a structured system prompt that describes the expected lifecycle sequence for that system. The model returns a JSON verdict (Normal or Anomaly) with a confidence rating, natural-language summary, and key signals. Evaluation metrics (accuracy, precision, recall, F1, confusion matrix) are computed against ground-truth labels and saved alongside the raw API responses.

## Repository Structure

```
project/
├── hadoop_pipeline.ipynb      # Full pipeline for the Hadoop YARN dataset
├── openstack_pipeline.ipynb   # Full pipeline for the OpenStack Nova dataset
├── log_pipeline_utils.py      # Shared utility functions used by both notebooks
├── results/
│   ├── hadoop_results.json    # Saved API responses + verdicts for Hadoop eval run
│   └── openstack_results.json # Saved API responses + verdicts for OpenStack eval run
├── data/
│   ├── Hadoop/                # Place extracted Hadoop log files here (not included)
│   └── OpenStack/             # Place extracted OpenStack log files here (not included)
└── README.md                  # This file
```

## Environment Setup

### Requirements

```bash
pip install pandas numpy tiktoken openai anthropic jupyter matplotlib seaborn
```

All packages are imported at the top of each notebook. `tiktoken` is used for accurate GPT-4o token counting; if it is not installed the pipeline falls back to a `len(text) // 4` approximation. The `anthropic` package is listed for completeness — the current implementation calls the OpenAI API only.

### API Key

Both notebooks call the OpenAI API. Set your key as an environment variable before launching Jupyter:

```bash
export OPENAI_API_KEY=sk-...
```

On Windows (PowerShell):

```powershell
$env:OPENAI_API_KEY = "sk-..."
```

The key is read at call time by `log_pipeline_utils.call_llm` via `os.environ["OPENAI_API_KEY"]`. It is never written to disk or committed to the repository.

The notebooks use the model string `"gpt-4o"`. To switch provider or model, update `CONFIG["model"]` in the **Section 0 — Setup** cell of each notebook. No other changes are needed because the model name flows through to `call_llm` from `CONFIG`.

## Data Download

Raw log files are not included in this repository. Download them from the loghub Zenodo archive:

**Hadoop YARN**
```bash
wget -O Hadoop.zip "https://zenodo.org/records/8196385/files/Hadoop.zip?download=1"
unzip Hadoop.zip -d data/Hadoop/
```

**OpenStack Nova**
```bash
wget -O OpenStack.tar.gz "https://zenodo.org/records/8196385/files/OpenStack.tar.gz?download=1"
tar -xzf OpenStack.tar.gz -C data/OpenStack/
```

After extraction the layout expected by the notebooks is:

```
data/Hadoop/
    abnormal_label.txt
    <app_id>/          # one directory per YARN application, e.g. application_1445087491497_0001/
        <container>.log

data/OpenStack/
    openstack_normal1.log
    openstack_normal2.log
    openstack_abnormal.log
    anomaly_labels.txt
```

**Hadoop label correction:** The loghub Hadoop label file contains 6 mislabelled jobs documented in [loghub GitHub issue #56](https://github.com/logpai/loghub/issues/56). The notebook applies a `LABEL_CORRECTIONS` dict in Section 0 that flips those 6 job IDs to their correct labels before any analysis is performed.

## Run Order

1. **`hadoop_pipeline.ipynb`** — run top to bottom. Each section is headed by a markdown cell explaining the decision being made:
   - **Section 0 — Setup and Data Loading**: parse label file, apply label corrections, load all container logs into a single DataFrame.
   - **Section 1 — Filtering Technique Comparison**: compare three filters (log-level threshold, keyword match, regex pattern) and select the one that best preserves anomaly signal while reducing noise.
   - **Section 2 — Chunking Technique Comparison**: compare four strategies (job-ID grouping, sliding window, hybrid signal-aware truncation, component-aware grouping) on token budget and label integrity metrics.
   - **Section 3 — Prompt Engineering**: define `SYSTEM_PROMPT` and `USER_MESSAGE_TEMPLATE`, run a 2-chunk smoke test, then run the full evaluation (55 API calls).
   - **Section 4 — Inspect Output**: print representative chunks and the results table.

2. **`openstack_pipeline.ipynb`** — run top to bottom. Same section structure, OpenStack-specific values for the regex, keyword list, chunking key (VM instance UUID instead of YARN application ID), and system prompt. The evaluation uses stratified sampling (7 chunks: 4 Normal + 3 Anomaly) rather than the full 2,069-instance pool.

3. **Section 3 (Prompt Engineering) in both notebooks makes live API calls.** Estimated cost: **\$0.10–0.20 per full run** at GPT-4o pricing (\$2.50/1M input tokens, \$10/1M output tokens). The Hadoop full run is ~55 calls; the OpenStack sampled run is 7 calls.

4. **Results are saved** to `results/hadoop_results.json` and `results/openstack_results.json` immediately after each API run. All subsequent cells (metrics, confusion matrix, results table) load from the JSON file, so the API is not re-called unless you delete the results file and re-run Section 3.

## Key Configuration

Both notebooks define a `CONFIG` dict in **Section 0**. All tunable parameters are centralised there:

| Parameter | Description |
|---|---|
| `token_limit` | Maximum tokens per chunk sent to the LLM (default 3000) |
| `log_level_threshold` | Log levels kept by the level filter, e.g. `["WARNING", "ERROR", "CRITICAL"]` |
| `keywords` | Keyword list for the keyword filter |
| `regex_patterns` | Regex patterns for the regex filter |
| `tiktoken_encoding` | Encoding name passed to tiktoken (default `"cl100k_base"`) |

To change the model, update `CONFIG["model"]` only — no other changes are needed.

## Note on Data

Raw log files are not included in this repository due to file size (the Hadoop archive is ~1.5 GB uncompressed). The `data/Hadoop/` and `data/OpenStack/` directories contain only `.gitkeep` placeholder files so the directory structure is preserved in Git. Download links are in the **Data Download** section above.
