"""
log_pipeline_utils.py — Shared pipeline utilities for log analysis notebooks.

Provides reusable functions for the ingestion → filtering → chunking →
evaluation pipeline.  All dataset-specific values (CONFIG, SYSTEM_PROMPT,
log regex, label dicts) stay in each individual notebook.

Public API
----------
Token counter (call setup_token_counter once per notebook before chunking):
    setup_token_counter(encoding)  → initialises module-level count_tokens()
    count_tokens(text)             → int

Log line parsing:
    parse_log_line(raw_line, log_re, job_id, container)  → dict

Filtering:
    filter_log_level(df, cfg)                                      → DataFrame
    filter_keyword(df, cfg)                                        → DataFrame
    filter_regex(df, cfg)                                          → DataFrame
    compute_filter_metrics(name, filtered_df, original_df,
                           labels, is_anomaly)                     → dict

Chunking  (key_field defaults to "job_id"; pass a different column name for
           datasets whose grouping key lives in a different column):
    chunk_by_job(df, labels_dict, is_anomaly_dict, cfg,
                 key_field)                                        → list[dict]
    chunk_sliding_window(df, labels_dict, is_anomaly_dict, cfg,
                         key_field)                                → list[dict]
    chunk_by_job_truncated(df, labels_dict, is_anomaly_dict, cfg,
                           key_field)                              → list[dict]
    chunk_by_component(df, labels_dict, is_anomaly_dict, cfg,
                       key_field, subkey_field)                    → list[dict]
    compute_chunk_metrics(name, chunks, is_anomaly_dict, cfg,
                          check_boundary)                          → dict

API call and evaluation:
    build_user_message(chunk, user_message_template)               → str
    parse_llm_response(raw_text)                                   → dict
    call_llm(system_prompt, user_message, model, max_tokens)       → str
    run_evaluation(chunks, system_prompt, user_message_template,
                   model, max_tokens, sleep_between_calls,
                   output_file)                                    → DataFrame
    compute_evaluation_metrics(results_df, all_labels,
                               output_file, dataset_name)         → DataFrame
    build_results_table(results_df)                                → DataFrame

Utilities:
    print_chunk(chunk, max_lines)
"""

import json
import os
import re
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

try:
    import tiktoken
    _TIKTOKEN_AVAILABLE = True
except ImportError:
    _TIKTOKEN_AVAILABLE = False


# ── Token counting ─────────────────────────────────────────────────────────────

def _count_tokens_approx(text):
    """Fallback: approximate token count as total chars / 4."""
    return max(1, len(text) // 4)


# Module-level token counter — replaced by setup_token_counter().
count_tokens = _count_tokens_approx


def setup_token_counter(encoding="cl100k_base"):
    """
    Initialise the module-level ``count_tokens`` function.

    Call this once at the top of each notebook, passing
    ``CONFIG["tiktoken_encoding"]``.  If tiktoken is not installed the
    char/4 approximation is used silently.

    Returns the active counting function so callers can store it locally
    if they prefer.
    """
    global count_tokens
    if _TIKTOKEN_AVAILABLE:
        enc = tiktoken.get_encoding(encoding)
        def _tiktoken_counter(text):
            return len(enc.encode(text))
        count_tokens = _tiktoken_counter
        print(f"Token counter: tiktoken ({encoding})")
    else:
        count_tokens = _count_tokens_approx
        print("Token counter: char/4 approximation (tiktoken not installed)")
    return count_tokens


# ── Log line parsing ───────────────────────────────────────────────────────────

def parse_log_line(raw_line, log_re, job_id, container=None):
    """
    Parse a single raw log line using the caller-supplied compiled regex.

    The regex must use named or positional groups that map to:
      group(1) → timestamp
      group(2) → log_level
      group(3) → thread  (or PID, or any secondary identifier)
      group(4) → component
      group(5) → message

    Unmatched lines are stored as continuation / stack-trace lines with
    all structured fields set to ``None``; ``message`` is set to
    ``raw_line`` so keyword filters still reach them.

    Parameters
    ----------
    raw_line  : str   — one line from a log file (newline already stripped)
    log_re    : re.Pattern — compiled regex (see format above)
    job_id    : str   — grouping key for this line (e.g. application ID,
                        request ID, or any other dataset-specific entity)
    container : str | None — optional secondary identifier (container name,
                             filename, etc.)

    Returns
    -------
    dict with keys: raw_line, timestamp, log_level, thread, component,
                    message, job_id, container
    """
    m = log_re.match(raw_line)
    if m:
        return {
            "raw_line":  raw_line,
            "timestamp": m.group(1),
            "log_level": m.group(2),
            "thread":    m.group(3),
            "component": m.group(4),
            "message":   m.group(5),
            "job_id":    job_id,
            "container": container,
        }
    # Continuation line / stack trace — no structured fields
    return {
        "raw_line":  raw_line,
        "timestamp": None,
        "log_level": None,
        "thread":    None,
        "component": None,
        "message":   raw_line,  # raw_line doubles as message for keyword matching
        "job_id":    job_id,
        "container": container,
    }


# ── Filtering functions ────────────────────────────────────────────────────────

def filter_log_level(df, cfg):
    """
    Technique 1 — keep only lines whose log level appears in
    ``cfg["log_level_threshold"]`` (e.g. ``["WARN", "ERROR", "FATAL"]``).
    """
    threshold = cfg["log_level_threshold"]
    return df[df["log_level"].isin(threshold)].copy()


def filter_keyword(df, cfg):
    """
    Technique 2 — keep any line whose message contains a keyword from
    ``cfg["keywords"]`` (case-insensitive) OR whose log level is in the
    threshold list.  Operates on both parsed lines and unparsed continuation
    lines (message == raw_line for those).
    """
    keywords  = cfg["keywords"]
    threshold = cfg["log_level_threshold"]
    kw_pattern = "|".join(re.escape(k) for k in keywords)
    mask_kw    = df["message"].str.contains(kw_pattern, case=False, na=False, regex=True)
    mask_level = df["log_level"].isin(threshold)
    return df[mask_kw | mask_level].copy()


def filter_regex(df, cfg):
    """
    Technique 3 — keep lines matching any pattern in
    ``cfg["regex_patterns"]``.  Applied to ``raw_line`` so that stack-trace
    continuation lines are caught even when they lack a log level.
    """
    patterns = cfg["regex_patterns"]
    combined = "|".join(f"(?:{p})" for p in patterns)
    mask = df["raw_line"].str.contains(combined, na=False, regex=True)
    return df[mask].copy()


def compute_filter_metrics(name, filtered_df, original_df, labels, is_anomaly):
    """
    Return a metrics dict for one filtering technique.

    Parameters
    ----------
    name        : str         — technique label used as an index key
    filtered_df : DataFrame   — subset produced by the filtering function
    original_df : DataFrame   — full pre-filter DataFrame
    labels      : dict        — {job_id: label_str}
    is_anomaly  : dict        — {job_id: bool}

    Keys in the returned dict
    -------------------------
    anomaly_jobs_zero_lines  — anomaly jobs entirely filtered out
                               (disqualifier if > 0)
    normal_jobs_zero_lines   — normal jobs entirely filtered out
                               (good: reduces noise)
    signal_to_noise_ratio    — mean anomaly lines / mean normal lines
                               (higher is better)
    """
    n_total    = len(original_df)
    n_retained = len(filtered_df)

    all_job_ids   = set(original_df["job_id"].unique())
    anomaly_jobs  = {jid for jid, a in is_anomaly.items() if a     and jid in all_job_ids}
    normal_jobs   = {jid for jid, a in is_anomaly.items() if not a and jid in all_job_ids}

    retained_per_job = filtered_df.groupby("job_id").size()

    anomaly_zero = sum(1 for j in anomaly_jobs if retained_per_job.get(j, 0) == 0)
    normal_zero  = sum(1 for j in normal_jobs  if retained_per_job.get(j, 0) == 0)

    anomaly_counts = retained_per_job[retained_per_job.index.isin(anomaly_jobs)]
    normal_counts  = retained_per_job[retained_per_job.index.isin(normal_jobs)]

    # Include jobs with zero retained lines in the mean so the mean is not overstated
    for j in anomaly_jobs:
        if j not in retained_per_job.index:
            anomaly_counts = pd.concat([anomaly_counts, pd.Series([0], index=[j])])
    for j in normal_jobs:
        if j not in retained_per_job.index:
            normal_counts = pd.concat([normal_counts, pd.Series([0], index=[j])])

    mean_anomaly = anomaly_counts.mean()
    mean_normal  = normal_counts.mean()
    snr = mean_anomaly / mean_normal if mean_normal > 0 else float("inf")

    return {
        "technique":                  name,
        "lines_retained":             n_retained,
        "pct_retained":               round(n_retained / n_total * 100, 2),
        "anomaly_jobs_zero_lines":    anomaly_zero,
        "normal_jobs_zero_lines":     normal_zero,
        "mean_lines_per_anomaly_job": round(float(mean_anomaly), 1),
        "mean_lines_per_normal_job":  round(float(mean_normal), 1),
        "signal_to_noise_ratio":      round(float(snr), 3),
    }


# ── Chunking helpers ───────────────────────────────────────────────────────────

def _make_chunk(chunk_id, job_id, lines, labels_dict, is_anomaly_dict, **extra):
    """
    Build a chunk dict, compute its token count, and attach label fields.

    The output dict always contains:
      chunk_id, job_id, lines, token_count, label, is_anomaly
    plus any keyword arguments supplied via ``**extra``.
    """
    text = "\n".join(lines)
    return {
        "chunk_id":    chunk_id,
        "job_id":      job_id,
        "lines":       lines,
        "token_count": count_tokens(text),
        "label":       labels_dict.get(job_id, "Unknown"),
        "is_anomaly":  is_anomaly_dict.get(job_id, False),
        **extra,
    }


# ── Chunking functions ─────────────────────────────────────────────────────────

def chunk_by_job(df, labels_dict, is_anomaly_dict, cfg, key_field="job_id"):
    """
    Technique 1 — Job ID grouping.

    All filtered lines for each unique value of ``key_field`` → one chunk.
    Preserves natural job/request boundaries; label assignment is unambiguous.

    Parameters
    ----------
    key_field : str — DataFrame column to group by (default "job_id";
                      use "request_id" for OpenStack, etc.)
    """
    chunks = []
    for i, (key_val, grp) in enumerate(df.groupby(key_field, sort=True)):
        chunks.append(_make_chunk(
            f"job_{i}", key_val, grp["raw_line"].tolist(),
            labels_dict, is_anomaly_dict,
        ))
    return chunks


def chunk_sliding_window(df, labels_dict, is_anomaly_dict, cfg, key_field="job_id"):
    """
    Technique 2 — Fixed sliding window.

    Window size and overlap are taken from ``cfg["window_size"]`` and
    ``cfg["overlap"]``.  Job/request boundaries are ignored — consecutive
    lines from different entities can appear in the same window.

    Label assignment: majority-vote on ``key_field`` within the window.
    Boundary violation flag: set when more than one unique value of
    ``key_field`` appears in the window.

    Parameters
    ----------
    key_field : str — DataFrame column used for majority-vote labelling
                      and boundary-violation detection.
    """
    window  = cfg["window_size"]
    overlap = cfg["overlap"]
    step    = window - overlap
    all_lines = df[["raw_line", key_field]].reset_index(drop=True)

    chunks = []
    i = 0
    chunk_idx = 0
    while i < len(all_lines):
        slice_df = all_lines.iloc[i: i + window]
        lines    = slice_df["raw_line"].tolist()
        keys_in_window = slice_df[key_field].unique().tolist()
        primary_key    = slice_df[key_field].mode().iloc[0]

        chunk = _make_chunk(
            f"window_{chunk_idx}", primary_key, lines,
            labels_dict, is_anomaly_dict,
            boundary_violation=(len(keys_in_window) > 1),
            unique_job_ids=keys_in_window,
        )
        chunks.append(chunk)
        i += step
        chunk_idx += 1
    return chunks


def chunk_by_job_truncated(df, labels_dict, is_anomaly_dict, cfg, key_field="job_id"):
    """
    Technique 3 — Job ID grouping with hybrid signal-aware truncation.

    For jobs/requests whose token count fits within ``cfg["token_limit"]``:
    no change.

    For oversized entities the selection strategy is:
      1. First 10 lines   — initialisation / setup context.
      2. All lines at signal log levels — guaranteed failure signal regardless
         of where in the log they appear.
      3. Last 10 lines    — completion / shutdown context.
      Lines falling into more than one category are kept once, in original
      order (dedup via sorted set-union of indices).

    If the hybrid selection still exceeds ``token_limit`` (rare; occurs when
    a job has many signal lines), the middle block of signal lines is trimmed:
    keep the first 5 and last 5 signal lines, drop the rest.  Head and tail
    lines are never trimmed.

    This is strictly better than positional head+tail truncation because it
    guarantees that failure events — which can occur anywhere in a long log —
    are always represented in the chunk.

    Parameters
    ----------
    key_field : str — DataFrame column to group by.
    """
    limit         = cfg["token_limit"]
    N_HEAD        = 10
    N_TAIL        = 10
    SIGNAL_LVLS   = set(cfg["log_level_threshold"])
    N_SIGNAL_TRIM = 5

    chunks = []
    for i, (key_val, grp) in enumerate(df.groupby(key_field, sort=True)):
        grp = grp.reset_index(drop=True)
        all_lines  = grp["raw_line"].tolist()
        all_levels = grp["log_level"].tolist()
        n = len(all_lines)

        text = "\n".join(all_lines)
        if count_tokens(text) <= limit:
            chunks.append(_make_chunk(
                f"job_trunc_{i}", key_val, all_lines,
                labels_dict, is_anomaly_dict,
            ))
            continue

        # ── Build candidate index sets ─────────────────────────────────────
        head_idx   = set(range(min(N_HEAD, n)))
        tail_idx   = set(range(max(0, n - N_TAIL), n))
        signal_idx = {idx for idx, lvl in enumerate(all_levels)
                      if lvl in SIGNAL_LVLS}

        keep_idx = sorted(head_idx | signal_idx | tail_idx)
        selected = [all_lines[idx] for idx in keep_idx]

        if count_tokens("\n".join(selected)) <= limit:
            chunks.append(_make_chunk(
                f"job_trunc_{i}", key_val, selected,
                labels_dict, is_anomaly_dict,
            ))
            continue

        # ── Still over limit: trim signal lines from the middle ────────────
        signal_positions_in_keep = [
            pos for pos, orig_idx in enumerate(keep_idx)
            if orig_idx in signal_idx
            and orig_idx not in head_idx
            and orig_idx not in tail_idx
        ]
        if len(signal_positions_in_keep) > 2 * N_SIGNAL_TRIM:
            trim_positions = set(
                signal_positions_in_keep[N_SIGNAL_TRIM:-N_SIGNAL_TRIM]
            )
        else:
            trim_positions = set()

        final_lines = [
            line for pos, line in enumerate(selected)
            if pos not in trim_positions
        ]
        chunks.append(_make_chunk(
            f"job_trunc_{i}", key_val, final_lines,
            labels_dict, is_anomaly_dict,
        ))

    return chunks


def chunk_by_component(
    df, labels_dict, is_anomaly_dict, cfg,
    key_field="job_id", subkey_field="component",
):
    """
    Technique 4 — Sub-key-aware chunking.

    Within each group defined by ``key_field``, lines are further divided by
    ``subkey_field`` (e.g. Java component class for Hadoop, OpenStack service
    module for OpenStack).  Unparsed continuation lines (subkey_field=None)
    are grouped under the special key ``"_continuation"`` so they are not
    lost.

    Produces finer-grained chunks; useful when different sub-components
    exhibit distinct failure signatures.

    Parameters
    ----------
    key_field    : str — primary grouping column (default "job_id")
    subkey_field : str — secondary grouping column (default "component")
    """
    chunks = []
    chunk_idx = 0
    df_work = df.copy()
    df_work[subkey_field] = df_work[subkey_field].fillna("_continuation")

    for key_val, key_grp in df_work.groupby(key_field, sort=True):
        for subkey_val, sub_grp in key_grp.groupby(subkey_field, sort=True):
            lines = sub_grp["raw_line"].tolist()
            chunks.append(_make_chunk(
                f"comp_{chunk_idx}", key_val, lines,
                labels_dict, is_anomaly_dict,
                component=subkey_val,
            ))
            chunk_idx += 1
    return chunks


# ── Chunking metrics ───────────────────────────────────────────────────────────

def compute_chunk_metrics(name, chunks, is_anomaly_dict, cfg, check_boundary=False):
    """
    Return a metrics dict for one chunking technique.

    Parameters
    ----------
    name            : str   — technique label used as an index key
    chunks          : list  — list of chunk dicts
    is_anomaly_dict : dict  — {job_id: bool}
    cfg             : dict  — must contain "token_limit"
    check_boundary  : bool  — if True, count boundary_violations (sliding
                              window only)

    Keys in the returned dict
    -------------------------
    anomaly_jobs_covered — anomaly job IDs with ≥ 1 chunk assigned to them
    boundary_violations  — windows spanning > 1 job (None unless check_boundary)
    """
    token_counts = [c["token_count"] for c in chunks]
    over_limit   = sum(1 for t in token_counts if t > cfg["token_limit"])

    anomaly_jobs  = {jid for jid, a in is_anomaly_dict.items() if a}
    covered_jobs  = {c["job_id"] for c in chunks if c["is_anomaly"]}
    anomaly_covered = len(anomaly_jobs & covered_jobs)

    metrics = {
        "technique":            name,
        "total_chunks":         len(chunks),
        "min_tokens":           int(np.min(token_counts)),
        "max_tokens":           int(np.max(token_counts)),
        "mean_tokens":          round(float(np.mean(token_counts)), 1),
        "median_tokens":        round(float(np.median(token_counts)), 1),
        "chunks_over_limit":    over_limit,
        "anomaly_jobs_covered": anomaly_covered,
        "boundary_violations":  None,
    }

    if check_boundary:
        violations = sum(1 for c in chunks if c.get("boundary_violation", False))
        metrics["boundary_violations"] = violations

    return metrics


# ── API call and evaluation functions ─────────────────────────────────────────

def build_user_message(chunk, user_message_template):
    """
    Format a chunk dict into the user message string by substituting
    ``{log_lines}`` in the template.

    Parameters
    ----------
    chunk                : dict — chunk produced by one of the chunking functions
    user_message_template: str  — template string containing ``{log_lines}``
    """
    log_lines = "\n".join(chunk["lines"])
    return user_message_template.format(log_lines=log_lines)


def parse_llm_response(raw_text):
    """
    Parse JSON from the model response.

    Strips markdown fences (```json ... ```) if present, then parses.
    Raises ``json.JSONDecodeError`` if the result is not valid JSON.
    """
    text = raw_text.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        inner = lines[1:] if lines[-1].strip() == "```" else lines[1:]
        inner = [ln for ln in inner if ln.strip() != "```"]
        text = "\n".join(inner)
    return json.loads(text)


def call_llm(system_prompt, user_message, model="gpt-4o", max_tokens=1000):
    """
    Make a single chat-completion call via the OpenAI-compatible API.

    Reads the API key from the ``OPENAI_API_KEY`` environment variable.
    Raises ``EnvironmentError`` if the variable is not set.

    Parameters
    ----------
    system_prompt : str
    user_message  : str
    model         : str  — model identifier (default "gpt-4o")
    max_tokens    : int  — maximum tokens in the completion

    Returns
    -------
    str — raw response text from the model
    """
    from openai import OpenAI

    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise EnvironmentError(
            "OPENAI_API_KEY environment variable is not set. "
            "Set it before calling: import os; os.environ['OPENAI_API_KEY'] = 'your-key'"
        )
    client = OpenAI(api_key=api_key)
    response = client.chat.completions.create(
        model=model,
        max_tokens=max_tokens,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user",   "content": user_message},
        ],
    )
    return response.choices[0].message.content


def run_evaluation(
    chunks,
    system_prompt,
    user_message_template,
    model="gpt-4o",
    max_tokens=1000,
    sleep_between_calls=0.5,
    output_file="results.json",
):
    """
    Run the full evaluation loop over all chunks, saving results to JSON.

    Each chunk produces one API call.  Results are accumulated and written to
    ``output_file`` so the evaluation metrics cell can be re-run without
    re-calling the API.

    Parameters
    ----------
    chunks               : list[dict]
    system_prompt        : str
    user_message_template: str  — contains ``{log_lines}`` placeholder
    model                : str
    max_tokens           : int
    sleep_between_calls  : float — seconds to sleep between calls (rate limit)
    output_file          : str   — path for the JSON results file

    Returns
    -------
    DataFrame — one row per chunk with evaluation results
    """
    results = []

    print(f"Running evaluation on {len(chunks)} chunks...")
    print(f"Model  : {model}")
    print(f"Sleep  : {sleep_between_calls}s between calls")
    print()

    for idx, chunk in enumerate(chunks):
        if idx > 0 and idx % 10 == 0:
            n_errors = sum(1 for r in results if r["parse_error"])
            print(f"  [{idx:>3}/{len(chunks)}] processed — {n_errors} parse errors so far")

        result = {
            "chunk_id":           chunk["chunk_id"],
            "job_id":             chunk["job_id"],
            "true_label":         chunk["label"],
            "true_is_anomaly":    chunk["is_anomaly"],
            "predicted_label":    None,
            "confidence":         None,
            "summary":            None,
            "severity":           None,
            "recommended_action": None,
            "key_signals":        [],
            "raw_response":       None,
            "parse_error":        False,
        }

        try:
            user_msg = build_user_message(chunk, user_message_template)
            raw      = call_llm(system_prompt, user_msg, model=model, max_tokens=max_tokens)
            result["raw_response"] = raw

            try:
                parsed = parse_llm_response(raw)
                result["predicted_label"]    = parsed.get("verdict")
                result["confidence"]         = parsed.get("confidence")
                result["summary"]            = parsed.get("summary")
                result["severity"]           = parsed.get("severity")
                result["recommended_action"] = parsed.get("recommended_action")
                result["key_signals"]        = parsed.get("key_signals", [])
            except (json.JSONDecodeError, KeyError) as e:
                result["parse_error"]  = True
                result["raw_response"] = f"PARSE_ERROR: {e}\n---\n{raw}"

        except Exception as e:
            result["parse_error"]  = True
            result["raw_response"] = f"API_ERROR: {e}"

        results.append(result)

        if idx < len(chunks) - 1:
            time.sleep(sleep_between_calls)

    n_errors   = sum(1 for r in results if r["parse_error"])
    results_df = pd.DataFrame(results)

    print(f"\nCompleted: {len(results)} calls, {n_errors} parse/API errors")
    results_df.to_json(output_file, orient="records", indent=2)
    print(f"Results saved to {output_file}")
    print(results_df[["job_id", "true_label", "predicted_label", "confidence", "parse_error"]].to_string())

    return results_df


def compute_evaluation_metrics(
    results_df,
    all_labels,
    output_file="evaluation_metrics.png",
    dataset_name="",
):
    """
    Compute and display accuracy, confusion matrix, per-class precision/recall,
    and confidence-calibration table.  Saves a two-panel chart to ``output_file``.

    Parameters
    ----------
    results_df  : DataFrame — output of ``run_evaluation`` or loaded from JSON
    all_labels  : list[str] — ordered list of all possible label strings
    output_file : str       — path for the saved chart PNG
    dataset_name: str       — appears in chart title (e.g. "Hadoop", "OpenStack")

    Returns
    -------
    DataFrame — per-class precision/recall/F1 table
    """
    n_errors = int(results_df["parse_error"].sum())
    print(f"Total rows     : {len(results_df)}")
    print(f"Parse errors   : {n_errors} (excluded from all metrics below)")

    eval_df = results_df[~results_df["parse_error"]].copy()
    print(f"Rows evaluated : {len(eval_df)}")
    print()

    eval_df["true_is_anomaly"] = eval_df["true_label"] != "Normal"
    eval_df["pred_is_anomaly"] = eval_df["predicted_label"] != "Normal"
    eval_df["correct"]         = eval_df["predicted_label"] == eval_df["true_label"]

    acc        = eval_df["correct"].mean()
    binary_acc = (eval_df["pred_is_anomaly"] == eval_df["true_is_anomaly"]).mean()
    n_binary   = int((eval_df["pred_is_anomaly"] == eval_df["true_is_anomaly"]).sum())

    print(f"Overall accuracy (multi-class)  : {acc:.1%}  ({int(eval_df['correct'].sum())}/{len(eval_df)})")
    print(f"Binary accuracy (anomaly/normal): {binary_acc:.1%}  ({n_binary}/{len(eval_df)})")
    print()

    # ── Confusion matrix ──────────────────────────────────────────────────────
    cm = pd.crosstab(
        eval_df["true_label"],
        eval_df["predicted_label"],
        rownames=["True"],
        colnames=["Predicted"],
    ).reindex(index=all_labels, columns=all_labels, fill_value=0)

    print("=== Confusion Matrix ===")
    print(cm.to_string())
    print()

    # ── Per-class precision / recall ──────────────────────────────────────────
    print("=== Per-Class Precision / Recall ===")
    pr_rows = []
    for label in all_labels:
        tp = int(((eval_df["true_label"] == label) & (eval_df["predicted_label"] == label)).sum())
        fp = int(((eval_df["true_label"] != label) & (eval_df["predicted_label"] == label)).sum())
        fn = int(((eval_df["true_label"] == label) & (eval_df["predicted_label"] != label)).sum())
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall    = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * precision * recall / (precision + recall)
              if (precision + recall) > 0 else 0.0)
        pr_rows.append({
            "label":     label,
            "support":   tp + fn,
            "TP":        tp,
            "FP":        fp,
            "FN":        fn,
            "precision": round(precision, 3),
            "recall":    round(recall, 3),
            "f1":        round(f1, 3),
        })

    pr_df = pd.DataFrame(pr_rows).set_index("label")
    print(pr_df.to_string())
    print()

    # ── False positives on Normal chunks ──────────────────────────────────────
    fp_normal = eval_df[(eval_df["true_label"] == "Normal") & (eval_df["pred_is_anomaly"])]
    print("=== False Positives on Normal Chunks ===")
    print(f"Count: {len(fp_normal)} / {int((eval_df['true_label'] == 'Normal').sum())} Normal chunks")
    if not fp_normal.empty:
        print(fp_normal[["job_id", "predicted_label", "confidence", "summary"]].to_string(index=False))
    print()

    # ── Confidence calibration ─────────────────────────────────────────────────
    print("=== Confidence Distribution (Correct vs Incorrect) ===")
    conf_table = (
        eval_df.groupby(["confidence", "correct"])
        .size()
        .unstack(fill_value=0)
        .rename(columns={True: "Correct", False: "Incorrect"})
    )
    for col in ["Correct", "Incorrect"]:
        if col not in conf_table.columns:
            conf_table[col] = 0
    conf_table["Total"]       = conf_table["Correct"] + conf_table["Incorrect"]
    conf_table["Pct_Correct"] = (conf_table["Correct"] / conf_table["Total"] * 100).round(1)
    conf_table = conf_table.reindex(["High", "Medium", "Low"]).fillna(0)
    print(conf_table.to_string())
    print()

    # ── Plots ─────────────────────────────────────────────────────────────────
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    tick_labels = [lbl.replace(" ", "\n") for lbl in all_labels]

    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues", linewidths=0.5,
        ax=axes[0], cbar=False,
        xticklabels=tick_labels, yticklabels=tick_labels,
    )
    axes[0].set_title("Confusion Matrix", fontweight="bold", fontsize=12)
    axes[0].set_xlabel("Predicted label", fontsize=10)
    axes[0].set_ylabel("True label", fontsize=10)

    x      = np.arange(len(all_labels))
    width  = 0.35
    bars_p = axes[1].bar(x - width / 2, pr_df["precision"], width,
                         label="Precision", color="#4C72B0", alpha=0.85)
    bars_r = axes[1].bar(x + width / 2, pr_df["recall"],    width,
                         label="Recall",    color="#DD8452", alpha=0.85)

    for bar in list(bars_p) + list(bars_r):
        h = bar.get_height()
        axes[1].text(bar.get_x() + bar.get_width() / 2, h + 0.01,
                     f"{h:.2f}", ha="center", va="bottom", fontsize=8)

    axes[1].set_xticks(x)
    axes[1].set_xticklabels(tick_labels, fontsize=9)
    axes[1].set_ylim(0, 1.15)
    axes[1].set_ylabel("Score")
    axes[1].set_title("Per-Class Precision and Recall", fontweight="bold", fontsize=12)
    axes[1].legend()
    axes[1].axhline(1.0, color="grey", linewidth=0.5, linestyle="--")

    title = f"LLM Anomaly Detection — {dataset_name} Evaluation Results" if dataset_name else \
            "LLM Anomaly Detection — Evaluation Results"
    plt.suptitle(title, fontsize=14, fontweight="bold", y=1.01)
    plt.tight_layout()
    plt.savefig(output_file, dpi=120, bbox_inches="tight")
    plt.show()
    print(f"Chart saved to {output_file}")

    return pr_df


def build_results_table(results_df):
    """
    Build and print a sorted results display table from the evaluation output.

    Mismatches (✗) are sorted first; within each match group rows are sorted
    by true label.  Prints a summary count line and the full table; also
    highlights any false positives on Normal chunks.

    Parameters
    ----------
    results_df : DataFrame — output of ``run_evaluation`` or loaded from JSON

    Returns
    -------
    DataFrame — the display table (suitable for use in Streamlit, etc.)
    """
    n_errors = int(results_df["parse_error"].sum())
    if n_errors:
        print(f"Note: {n_errors} rows excluded (parse_error=True)")

    eval_df = results_df[~results_df["parse_error"]].copy()

    display_df = eval_df[["job_id", "true_label", "predicted_label", "confidence", "summary"]].copy()
    display_df["Match"] = display_df.apply(
        lambda r: "✓" if r["predicted_label"] == r["true_label"] else "✗",
        axis=1,
    )
    display_df["summary"] = display_df["summary"].str[:80].str.rstrip() + "..."

    display_df["_sort_mismatch"] = (display_df["Match"] == "✗").astype(int)
    display_df = (
        display_df
        .sort_values(["_sort_mismatch", "true_label"], ascending=[False, True])
        .drop(columns=["_sort_mismatch"])
        .reset_index(drop=True)
    )
    display_df.columns = ["Job ID", "True Label", "Predicted Label", "Confidence", "Summary", "Match"]

    print("=== Evaluation Results Table ===")
    print(f"Total: {len(display_df)}  |  "
          f"Correct: {(display_df['Match'] == '✓').sum()}  |  "
          f"Wrong: {(display_df['Match'] == '✗').sum()}")
    print()

    with pd.option_context("display.max_rows", None, "display.max_colwidth", 85, "display.width", 200):
        print(display_df.to_string(index=True))

    fp_normal = display_df[
        (display_df["True Label"] == "Normal") &
        (display_df["Predicted Label"] != "Normal")
    ]
    print()
    if fp_normal.empty:
        print("✓ No false positives on Normal chunks — safe to demo.")
    else:
        print(f"⚠  {len(fp_normal)} false positive(s) on Normal chunks:")
        print(fp_normal[["Job ID", "Predicted Label", "Confidence", "Summary"]].to_string(index=False))

    return display_df


# ── Debug utilities ────────────────────────────────────────────────────────────

def print_chunk(chunk, max_lines=30):
    """Pretty-print a chunk dict.  Truncates long line lists for readability."""
    print("=" * 70)
    print(f"chunk_id    : {chunk['chunk_id']}")
    print(f"job_id      : {chunk['job_id']}")
    print(f"label       : {chunk['label']}")
    print(f"is_anomaly  : {chunk['is_anomaly']}")
    print(f"token_count : {chunk['token_count']}")
    print(f"n_lines     : {len(chunk['lines'])}")
    if "component" in chunk:
        print(f"component   : {chunk['component']}")
    print("-" * 70)
    lines = chunk["lines"]
    if len(lines) > max_lines:
        for ln in lines[:max_lines // 2]:
            print(ln)
        print(f"  ... [{len(lines) - max_lines} lines omitted for display] ...")
        for ln in lines[-(max_lines // 2):]:
            print(ln)
    else:
        for ln in lines:
            print(ln)
    print()
