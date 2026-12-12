import sys
from pathlib import Path as _PackagePath
sys.path.insert(0,str(_PackagePath(__file__).resolve().parents[1]))
from amq_bench.scoring import score_record as _amq_score
from amq_bench.repositories import materialize_snapshot
from amq_bench.generation import EVALUATION_BUILD_TIMEOUT
import argparse
import asyncio
import json
import logging
import os
import re
import shutil
import subprocess
import tempfile
import time
import socket
import docker
import openai
import numpy as np
from datetime import datetime
from dotenv import load_dotenv
from contextlib import closing
from mcp import ClientSession

load_dotenv(_PackagePath(__file__).resolve().parents[1] / ".env")
from mcp.client.sse import sse_client
from typing import Dict, Any, List, Optional, Tuple

from sentence_transformers import SentenceTransformer
from scipy.optimize import linear_sum_assignment

# --- Configuration ---
BENCHMARK_FILE = "data/amq_bench.jsonl"
SUBMISSIONS_DIR = "submissions"
RESULTS_DIR = "results"
LOGS_DIR = os.path.join(RESULTS_DIR, "logs")
LLM_API_KEY = os.getenv("LLM_API_KEY")
LLM_BASE_URL = os.getenv("LLM_BASE_URL", "https://openrouter.ai/api/v1")
EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"
PARAM_SIMILARITY_THRESHOLD = 0.5


def get_logger() -> logging.Logger:
    """Singleton logger for the benchmark module."""
    logger = logging.getLogger("amq_bench")
    if not logger.handlers:
        logger.setLevel(logging.DEBUG)
        console = logging.StreamHandler()
        console.setLevel(logging.INFO)
        console.setFormatter(logging.Formatter("%(message)s"))
        logger.addHandler(console)
    return logger


def add_file_handler(logger: logging.Logger, filepath: str) -> logging.FileHandler:
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    fh = logging.FileHandler(filepath, encoding="utf-8")
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(message)s"))
    logger.addHandler(fh)
    return fh


logger = get_logger()


# --- Embedding Utilities ---
class EmbeddingEngine:
    """Manages sentence-transformer model for semantic similarity computation."""

    def __init__(self, model_name: str = EMBEDDING_MODEL_NAME):
        logger.info("  Loading embedding model: %s...", model_name)
        self.model = SentenceTransformer(model_name)

    def encode(self, texts: List[str]) -> np.ndarray:
        return self.model.encode(texts, normalize_embeddings=True)

    def cosine_similarity_matrix(self, embs_a: np.ndarray, embs_b: np.ndarray) -> np.ndarray:
        return embs_a @ embs_b.T

    def cosine_similarity(self, text_a: str, text_b: str) -> float:
        embs = self.encode([text_a, text_b])
        return float(embs[0] @ embs[1])


def param_to_text(name: str, description: str = "", param_type: str = "") -> str:
    """Convert a parameter's metadata into a single text string for embedding."""
    parts = [name]
    if description:
        parts.append(description)
    if param_type:
        parts.append(f"(type: {param_type})")
    return ": ".join(parts)


REPO_CACHE_ROOT = os.environ.get("REPO_CACHE_ROOT", os.path.join(os.getcwd(), ".repo_cache"))
REPO_SEARCH_DIRS = [
    REPO_CACHE_ROOT,
]


def _is_valid_repo(path: str) -> bool:
    """Check that path is a usable git repo (has .git/HEAD and at least one file)."""
    if not os.path.isfile(os.path.join(path, ".git", "HEAD")):
        return False
    return any(f for f in os.listdir(path) if not f.startswith("."))


def _find_cached_repo(sample_id: str) -> Optional[str]:
    """Search for an existing clone in known workspace dirs."""
    for base in REPO_SEARCH_DIRS:
        for sub in [sample_id, os.path.join(sample_id, "source"),
                     os.path.join(sample_id, "cursor_work", "repo")]:
            path = os.path.join(base, sub)
            if _is_valid_repo(path):
                return path
    return None


def clone_repo(url: str, commit_sha: str, dest: str, sample_id: str = ""):
    """Clone repo with shared cache. Reuses existing clone if available."""
    if materialize_snapshot(url, commit_sha, dest):
        return
    if sample_id:
        cached = _find_cached_repo(sample_id)
        if cached:
            logger.info("  Repo cache hit: %s", cached)
            r = subprocess.run(["cp", "-al", cached, dest],
                               capture_output=True, timeout=120)
            if r.returncode == 0 and _is_valid_repo(dest):
                return
            if os.path.exists(dest):
                shutil.rmtree(dest)
            r = subprocess.run(["cp", "-a", cached, dest],
                               capture_output=True, timeout=300)
            if r.returncode == 0 and _is_valid_repo(dest):
                return
            if os.path.exists(dest):
                shutil.rmtree(dest)
            logger.info("  Cache copy failed, falling back to clone")

    logger.info("  Cloning %s @ %s...", url, commit_sha[:8])
    subprocess.run(["git", "clone", "--quiet", url, dest], check=True, timeout=600)
    subprocess.run(["git", "checkout", "--quiet", commit_sha], cwd=dest, check=True, timeout=30)

    if sample_id:
        cache_dir = os.path.join(REPO_CACHE_ROOT, sample_id)
        if not os.path.exists(cache_dir):
            try:
                os.makedirs(os.path.dirname(cache_dir), exist_ok=True)
                subprocess.run(["cp", "-al", dest, cache_dir],
                               capture_output=True, timeout=120)
                if _is_valid_repo(cache_dir):
                    logger.info("  Cached repo to %s", cache_dir)
                else:
                    shutil.rmtree(cache_dir, ignore_errors=True)
                    logger.warning("  Cache copy produced invalid repo, removed")
            except Exception:
                pass


# --- D1 Failure Attribution ---
class D1FailureClassifier:
    """Rule-based failure attribution from build/container logs."""

    # (pattern, category) — first match wins within each stage
    _BUILD_RULES: List[Tuple[str, str]] = [
        ("no such file or directory",      "dockerfile_error"),
        ("copy failed",                    "dockerfile_error"),
        ("not found: not a directory",     "dockerfile_error"),
        ("failed to resolve source",       "dockerfile_error"),
        ("manifest unknown",               "dockerfile_error"),
        ("pull access denied",             "dockerfile_error"),
        ("syntaxerror",                    "code_error"),
        ("indentationerror",               "code_error"),
        ("nameerror",                      "code_error"),
        ("no matching distribution",       "dependency_error"),
        ("could not find a version",       "dependency_error"),
        ("modulenotfounderror",            "dependency_error"),
        ("package not found",              "dependency_error"),
        ("conflicting dependencies",       "dependency_error"),
        ("failed building wheel",          "dependency_error"),
        ("command 'gcc' failed",           "dependency_error"),
        ("error: subprocess-exited-with-error", "dependency_error"),
    ]

    _HEALTH_RULES: List[Tuple[str, str]] = [
        ("importerror",                    "import_error"),
        ("modulenotfounderror",            "import_error"),
        ("no module named",               "import_error"),
        ("syntaxerror",                    "code_error"),
        ("indentationerror",               "code_error"),
        ("typeerror",                      "runtime_error"),
        ("attributeerror",                 "runtime_error"),
        ("keyerror",                       "runtime_error"),
        ("valueerror",                     "runtime_error"),
        ("filenotfounderror",              "runtime_error"),
        ("address already in use",         "port_conflict"),
        ("permission denied",              "runtime_error"),
    ]

    @classmethod
    def classify_build(cls, stderr: str) -> str:
        low = stderr.lower()
        for pattern, category in cls._BUILD_RULES:
            if pattern in low:
                return category
        return "build_unknown"

    @classmethod
    def classify_health(cls, container_logs: str, last_error: Optional[Exception] = None,
                        tools_empty: bool = False) -> str:
        if tools_empty:
            return "empty_tools"
        low = container_logs.lower()
        # Check if container crashed (very short logs or traceback)
        if "traceback" not in low and len(container_logs.strip()) < 20:
            return "crash_on_start"
        for pattern, category in cls._HEALTH_RULES:
            if pattern in low:
                return category
        err_str = str(last_error).lower() if last_error else ""
        if "connection refused" in err_str or "connect" in err_str:
            return "protocol_error"
        if "timeout" in err_str:
            return "protocol_error"
        return "health_unknown"


# --- Metric Definitions ---
class MetricCalculator:

    @staticmethod
    def serialize_tools(tools: List[Any]) -> List[Dict[str, Any]]:
        """Serialize MCP tool objects to JSON-safe dicts for storage."""
        result = []
        for t in tools:
            schema = t.inputSchema or {}
            result.append({
                "name": t.name,
                "description": t.description or "",
                "inputSchema": schema,
            })
        return result

    @staticmethod
    def evaluate_goe(tools: List[Any]) -> Dict[str, Any]:
        """
        Tool Selection Support and Argument Construction Support.
        Based on Norman's Gulf Theory: measures how well the schema
        supports agent tool selection and argument construction.
        """
        if not tools:
            return MetricCalculator._goe_defaults()

        # ========== Tool Selection Support ==========

        descs = [t.description or "" for t in tools]
        non_empty = [d for d in descs if d.strip()]

        # Coverage: fraction with non-empty descriptions
        tool_desc_coverage = len(non_empty) / len(tools)

        # Informativeness: avg token count of descriptions (capped at 1.0)
        if non_empty:
            avg_tokens = sum(len(d.split()) for d in non_empty) / len(non_empty)
        else:
            avg_tokens = 0.0
        tool_desc_informativeness = min(avg_tokens / 25.0, 1.0)

        # Distinguishability: min pairwise Jaccard distance between descriptions
        if len(non_empty) > 1:
            tokenized = [set(d.lower().split()) for d in non_empty]
            min_dist = 1.0
            for i in range(len(tokenized)):
                for j in range(i + 1, len(tokenized)):
                    union = len(tokenized[i] | tokenized[j])
                    inter = len(tokenized[i] & tokenized[j])
                    dist = 1.0 - (inter / union if union > 0 else 1.0)
                    min_dist = min(min_dist, dist)
            tool_desc_distinguishability = min_dist
        else:
            tool_desc_distinguishability = 1.0

        tool_count = len(tools)

        # ========== Argument Construction Support ==========

        all_params = []
        tools_with_required = 0
        for t in tools:
            schema = t.inputSchema or {}
            properties = schema.get("properties", {})
            required_set = set(schema.get("required", []))
            has_required_field = "required" in schema

            if has_required_field:
                tools_with_required += 1

            docstring_params = MetricCalculator._parse_docstring_params(t.description or "")

            for pname, pinfo in properties.items():
                desc = pinfo.get("description", "")
                if not desc.strip():
                    desc = docstring_params.get(pname, "")
                all_params.append({
                    "desc": desc,
                    "type": pinfo.get("type", ""),
                    "has_constraint": any(
                        k in pinfo for k in ("enum", "default", "format", "pattern", "minimum", "maximum")
                    ),
                    "required_clear": has_required_field,
                })

        n_params = len(all_params)
        if n_params > 0:
            param_desc_coverage = sum(1 for p in all_params if p["desc"].strip()) / n_params
            param_type_coverage = sum(1 for p in all_params if p["type"]) / n_params
            constraint_richness = sum(1 for p in all_params if p["has_constraint"]) / n_params
            required_clarity = sum(1 for p in all_params if p["required_clear"]) / n_params
        else:
            param_desc_coverage = 0.0
            param_type_coverage = 0.0
            constraint_richness = 0.0
            required_clarity = 0.0

        # ========== Aggregate ==========
        # TSS: Can the agent select the correct tool from the list?
        tss = (tool_desc_coverage + tool_desc_informativeness
               + tool_desc_distinguishability) / 3

        # ACS: Can the agent construct correct arguments?
        # NOTE: param_type_coverage and required_clarity are excluded from
        # scoring because they are auto-generated by the MCP SDK (FastMCP)
        # from Python type hints, providing no signal about design quality.
        # They are still recorded as metrics for transparency.
        acs = (param_desc_coverage + constraint_richness) / 2

        return {
            "goe_tool_desc_coverage": round(tool_desc_coverage, 4),
            "goe_tool_desc_informativeness": round(tool_desc_informativeness, 4),
            "goe_tool_desc_distinguishability": round(tool_desc_distinguishability, 4),
            "goe_tool_count": tool_count,
            "goe_param_count": n_params,
            "goe_param_desc_coverage": round(param_desc_coverage, 4),
            "goe_param_type_coverage": round(param_type_coverage, 4),
            "goe_constraint_richness": round(constraint_richness, 4),
            "goe_required_clarity": round(required_clarity, 4),
            "goe_tool_selection_support": round(tss, 4),
            "goe_arg_construction_support": round(acs, 4),
        }

    @staticmethod
    def _parse_docstring_params(docstring: str) -> Dict[str, str]:
        """Parse Google-style Args section from a docstring."""
        result = {}
        if not docstring:
            return result
        lines = docstring.split("\n")
        current_param = None
        current_desc = []
        in_args = False
        for line in lines:
            stripped = line.strip()
            if re.match(r"^(Args|Arguments|Parameters|Params)\s*:", stripped):
                in_args = True
                continue
            if re.match(r"^(Returns?|Raises?|Yields?|Notes?|Examples?|Attributes?)\s*:", stripped):
                in_args = False
                if current_param:
                    result[current_param] = " ".join(current_desc).strip()
                    current_param = None
                    current_desc = []
                continue
            if in_args:
                m = re.match(r"(\w+)\s*(?:\(.*?\))?\s*:\s*(.*)", stripped)
                if m:
                    if current_param:
                        result[current_param] = " ".join(current_desc).strip()
                    current_param = m.group(1)
                    current_desc = [m.group(2)] if m.group(2) else []
                elif current_param and stripped:
                    current_desc.append(stripped)
        if current_param:
            result[current_param] = " ".join(current_desc).strip()
        return result

    @staticmethod
    def _goe_defaults() -> Dict[str, Any]:
        return {k: 0 for k in [
            "goe_tool_desc_coverage", "goe_tool_desc_informativeness",
            "goe_tool_desc_distinguishability", "goe_tool_count", "goe_param_count",
            "goe_param_desc_coverage", "goe_param_type_coverage",
            "goe_constraint_richness", "goe_required_clarity",
            "goe_tool_selection_support", "goe_arg_construction_support",
        ]}

    # ------------------------------------------------------------------ #
    #  D2b: Gulf of Evaluation — runtime probing                          #
    # ------------------------------------------------------------------ #

    _RETURN_KEYWORDS = {"return", "output", "result", "produce", "generate", "respond", "yield"}
    _PROBE_TIMEOUT = 60.0

    @staticmethod
    def _synth_value(pinfo: Dict[str, Any]) -> Any:
        """Synthesize a plausible value from a JSON-Schema property descriptor."""
        if "enum" in pinfo:
            return pinfo["enum"][0]
        if "default" in pinfo:
            return pinfo["default"]
        ptype = pinfo.get("type", "string")
        if ptype == "integer":
            return int(pinfo.get("minimum", 1))
        if ptype == "number":
            return float(pinfo.get("minimum", 1.0))
        if ptype == "boolean":
            return True
        if ptype == "array":
            return [MetricCalculator._synth_value(pinfo.get("items", {}))] if "items" in pinfo else []
        if ptype == "object":
            return {}
        return "test_probe_value"

    @staticmethod
    def _build_valid_args(tool) -> Dict[str, Any]:
        schema = tool.inputSchema or {}
        props = schema.get("properties", {})
        required = set(schema.get("required", []))
        args = {}
        for pname in required:
            args[pname] = MetricCalculator._synth_value(props.get(pname, {}))
        return args

    @staticmethod
    def _pick_invalid_probe(tool) -> Optional[Tuple[Dict[str, Any], str]]:
        """Return (invalid_args, expected_param_name) or None if no probe possible."""
        schema = tool.inputSchema or {}
        props = schema.get("properties", {})
        required = set(schema.get("required", []))
        if required:
            return {}, next(iter(required))
        for pname, pinfo in props.items():
            if pinfo.get("type") in ("integer", "number", "boolean", "array", "object"):
                return {pname: "INVALID_TYPE_PROBE"}, pname
        return None

    @staticmethod
    def _is_structured(text: str) -> bool:
        text = text.strip()
        if not text:
            return False
        try:
            json.loads(text)
            return True
        except (json.JSONDecodeError, ValueError):
            return False

    @staticmethod
    async def evaluate_gov(session: "ClientSession", tools: List[Any]) -> Dict[str, Any]:
        """
        D2b: Gulf of Evaluation metrics.
        Active probing: calls each tool with valid/invalid inputs to measure
        result interpretability and error recoverability.
        """
        if not tools:
            return MetricCalculator._gov_defaults()

        n = len(tools)
        timeout = MetricCalculator._PROBE_TIMEOUT
        kw = MetricCalculator._RETURN_KEYWORDS

        # --- Static: return description coverage (substring match) ---
        return_desc_count = sum(
            1 for t in tools
            if any(w in (t.description or "").lower() for w in kw)
        )

        # --- Runtime probing ---
        structured_count = 0
        probed_valid = 0
        error_handled = 0
        error_specific = 0
        probed_invalid = 0
        probe_details: List[Dict[str, Any]] = []

        for t in tools:
            detail: Dict[str, Any] = {"tool": t.name}

            # ---- valid-input probe ----
            valid_args = MetricCalculator._build_valid_args(t)
            try:
                result = await asyncio.wait_for(
                    session.call_tool(t.name, arguments=valid_args), timeout=timeout,
                )
                text = result.content[0].text if result.content else ""
                probed_valid += 1
                is_struct = MetricCalculator._is_structured(text)
                if is_struct:
                    structured_count += 1
                detail["valid_ok"] = True
                detail["structured"] = is_struct
            except Exception as exc:
                probed_valid += 1
                detail["valid_ok"] = False
                detail["valid_error"] = str(exc)[:120]

            # ---- invalid-input probe ----
            inv = MetricCalculator._pick_invalid_probe(t)
            if inv is not None:
                inv_args, expect_param = inv
                try:
                    result = await asyncio.wait_for(
                        session.call_tool(t.name, arguments=inv_args), timeout=timeout,
                    )
                    text = result.content[0].text if result.content else ""
                    probed_invalid += 1
                    is_err = result.isError or "error" in text.lower()
                    if is_err:
                        error_handled += 1
                        if expect_param.lower() in text.lower():
                            error_specific += 1
                    detail["error_handled"] = is_err
                    detail["error_specific"] = expect_param.lower() in text.lower()
                except asyncio.TimeoutError:
                    probed_invalid += 1
                    detail["error_handled"] = False
                    detail["error_note"] = "timeout"
                except Exception:
                    probed_invalid += 1
                    detail["error_handled"] = False
                    detail["error_note"] = "crash"

            probe_details.append(detail)

        # --- Compute metrics ---
        gov_return_desc = return_desc_count / n
        gov_struct = structured_count / probed_valid if probed_valid else 0.0
        gov_err_rate = error_handled / probed_invalid if probed_invalid else 0.0
        gov_err_spec = error_specific / probed_invalid if probed_invalid else 0.0

        ri = (gov_return_desc + gov_struct) / 2
        er = (gov_err_rate + gov_err_spec) / 2

        return {
            "gov_return_desc_coverage": round(gov_return_desc, 4),
            "gov_response_structure_rate": round(gov_struct, 4),
            "gov_error_handling_rate": round(gov_err_rate, 4),
            "gov_error_specificity": round(gov_err_spec, 4),
            "gov_result_interpretability": round(ri, 4),
            "gov_error_recoverability": round(er, 4),
            "gov_probed_valid": probed_valid,
            "gov_probed_invalid": probed_invalid,
            "gov_probe_details": probe_details,
        }

    @staticmethod
    def _gov_defaults() -> Dict[str, Any]:
        return {
            "gov_return_desc_coverage": 0, "gov_response_structure_rate": 0,
            "gov_error_handling_rate": 0, "gov_error_specificity": 0,
            "gov_result_interpretability": 0, "gov_error_recoverability": 0,
            "gov_probed_valid": 0, "gov_probed_invalid": 0,
            "gov_probe_details": [],
        }

    @staticmethod
    def evaluate_d2(
        tools: List[Any],
        ground_truth: Dict[str, Any],
        engine: EmbeddingEngine,
        threshold: float = PARAM_SIMILARITY_THRESHOLD,
    ) -> Dict[str, Any]:
        """
        D2: Semantic Alignment
        - D2a: Parameter Coverage (Embedding + Hungarian matching)
        - D2b: Capability Coverage (description embedding similarity)
        - D2c: Complexity Adequacy (heuristic checks)
        """
        gt_params = ground_truth.get("expected_params", [])
        gt_capability = ground_truth.get("capability_description", "")

        # --- Flatten all generated params ---
        gen_params: List[Dict[str, str]] = []
        all_tool_descriptions: List[str] = []
        empty_tool_count = 0

        for tool in tools:
            desc = tool.description or ""
            if desc:
                all_tool_descriptions.append(desc)

            schema = tool.inputSchema or {}
            properties = schema.get("properties", {})
            if not properties:
                empty_tool_count += 1

            for pname, pinfo in properties.items():
                gen_params.append({
                    "name": pname,
                    "description": pinfo.get("description", ""),
                    "type": pinfo.get("type", ""),
                })

        # --- D2a: Parameter Coverage ---
        param_recall = 0.0
        param_precision = 0.0
        matched_pairs: List[Dict[str, Any]] = []

        if gt_params and gen_params:
            gt_texts = [param_to_text(p["name"], p.get("description", ""), p.get("type", "")) for p in gt_params]
            gen_texts = [param_to_text(p["name"], p.get("description", ""), p.get("type", "")) for p in gen_params]

            gt_embs = engine.encode(gt_texts)
            gen_embs = engine.encode(gen_texts)
            sim_matrix = engine.cosine_similarity_matrix(gt_embs, gen_embs)

            # Hungarian algorithm (minimize cost = 1 - similarity)
            cost_matrix = 1 - sim_matrix
            # Handle non-square matrix: pad if needed
            n_gt, n_gen = cost_matrix.shape
            if n_gt > 0 and n_gen > 0:
                gt_idx, gen_idx = linear_sum_assignment(cost_matrix)

                for gi, geni in zip(gt_idx, gen_idx):
                    sim = float(sim_matrix[gi][geni])
                    if sim >= threshold:
                        matched_pairs.append({
                            "golden": gt_params[gi]["name"],
                            "generated": gen_params[geni]["name"],
                            "similarity": round(sim, 4),
                        })

                param_recall = len(matched_pairs) / len(gt_params) if gt_params else 0
                param_precision = len(matched_pairs) / len(gen_params) if gen_params else 0

        # --- D2b: Capability Coverage ---
        capability_similarity = 0.0
        if gt_capability and all_tool_descriptions:
            combined_desc = " ".join(all_tool_descriptions)
            capability_similarity = engine.cosine_similarity(combined_desc, gt_capability)

        # --- D2c: Complexity Adequacy ---
        tool_count = len(tools)
        total_param_count = len(gen_params)
        empty_tool_ratio = empty_tool_count / tool_count if tool_count > 0 else 1.0

        return {
            "param_recall": round(param_recall, 4),
            "param_precision": round(param_precision, 4),
            "matched_pairs": matched_pairs,
            "capability_similarity": round(capability_similarity, 4),
            "tool_count": tool_count,
            "total_param_count": total_param_count,
            "empty_tool_ratio": round(empty_tool_ratio, 4),
        }

    @staticmethod
    async def verify_with_llm(
        final_response: str,
        task_intent: str,
        criteria: Dict[str, Any],
        model: str = "openai/gpt-4o-mini",
    ) -> Dict[str, Any]:
        """Use a small LLM as a structured fact-checking oracle for D3 verification."""
        keywords = criteria.get("keywords", [])
        kw_hint = f"\nExpected elements: {', '.join(keywords)}" if keywords else ""

        prompt = (
            "You are a strict verification oracle. Given a TASK and an AGENT RESPONSE, "
            "determine whether the response successfully completes the task.\n\n"
            "Rules:\n"
            "- Check if the response contains substantive results (numbers, data, analysis) relevant to the task.\n"
            "- Ignore language differences (Chinese/English). Focus on factual content.\n"
            "- A valid response must demonstrate that the tool was actually used and produced real output.\n"
            "- An empty, error-only, or irrelevant response is a FAIL.\n\n"
            f"TASK: {task_intent}\n"
            f"{kw_hint}\n\n"
            f"AGENT RESPONSE:\n{final_response[:3000]}\n\n"
            "Reply with EXACTLY one line: PASS or FAIL, followed by a one-sentence reason.\n"
            "Example: PASS: The response contains molecular property predictions with numerical values.\n"
            "Example: FAIL: The response is an error message and does not contain task results."
        )

        try:
            client = openai.AsyncOpenAI(api_key=LLM_API_KEY, base_url=LLM_BASE_URL)
            resp = await client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.0,
                max_tokens=100,
            )
            verdict_text = resp.choices[0].message.content.strip()
            passed = verdict_text.upper().startswith("PASS")
            return {"passed": passed, "verdict": verdict_text, "method": "llm_verify"}
        except Exception as e:
            return {"passed": False, "verdict": f"LLM verification error: {e}", "method": "llm_verify_error"}

    @staticmethod
    def _first_tool_matches(first_tool_name: Optional[str],
                            expected_capabilities: List[Dict[str, Any]]) -> Optional[bool]:
        """Check if first tool called matches any expected capability via token overlap.
        Returns None if no ground truth available."""
        if not expected_capabilities:
            return None
        if not first_tool_name:
            return False
        tool_tokens = set(first_tool_name.lower().replace("_", " ").split())
        for cap in expected_capabilities:
            cap_name = cap.get("name", "")
            cap_tokens = set(cap_name.lower().replace("_", " ").split())
            if not cap_tokens:
                continue
            overlap = len(tool_tokens & cap_tokens)
            union = len(tool_tokens | cap_tokens)
            if union > 0 and overlap / union >= 0.3:
                return True
        return False

    @staticmethod
    async def evaluate_d3(
        agent_result: Dict[str, Any],
        criteria: Dict[str, Any],
        task_intent: str = "",
        ground_truth: Optional[Dict[str, Any]] = None,
        verify_model: str = "openai/gpt-4o-mini",
    ) -> Dict[str, Any]:
        """
        D3: Functional Utility.
        Instance-specific script, followed by conditional LLM verification.
        Missing verification scripts do not yield a verified pass.
        """
        final_response = agent_result.get("final_answer", "")
        passed = False
        method = "none"
        llm_verdict = ""

        # Priority 1: verify_script (deterministic)
        verify_script = criteria.get("verify_script")
        if verify_script:
            try:
                exec_globals = {
                    "final_response": final_response,
                    "agent_result": agent_result,
                    "re": __import__("re"),
                    "json": __import__("json"),
                    "math": __import__("math"),
                }
                exec(verify_script, exec_globals)
                passed = True
                method = "verify_script"
            except Exception:
                passed = False
                method = "verify_script"

        # Supplement a failed script when an API key and response are available.
        if verify_script and not passed and LLM_API_KEY and final_response.strip():
            llm_result = await MetricCalculator.verify_with_llm(
                final_response, task_intent, criteria,
                model=verify_model,
            )
            llm_verdict = llm_result.get("verdict", "")
            if llm_result["passed"]:
                passed = True
                method = "verify_script+llm_verify"

        # first_tool_correct: match against expected_capabilities
        gt = ground_truth or {}
        expected_caps = gt.get("expected_capabilities", [])
        first_tool_name = agent_result.get("first_tool_name")
        first_correct = MetricCalculator._first_tool_matches(first_tool_name, expected_caps)

        return {
            "pass": passed,
            "method": method,
            "llm_verdict": llm_verdict,
            "turns": agent_result.get("turns", 0),
            "errors": agent_result.get("errors", 0),
            "total_calls": agent_result.get("total_calls", 0),
            "successful_calls": agent_result.get("successful_calls", 0),
            "tool_call_success_rate": agent_result.get("tool_call_success_rate", 0.0),
            "first_tool_correct": first_correct,
            "first_tool_name": first_tool_name,
            "retry_count": agent_result.get("retry_count", 0),
        }


class BenchmarkRunner:
    def __init__(self, solver_model: str, baseline_id: str, skip_d3: bool = False,
                 verify_model: str = "openai/gpt-4o-mini"):
        self.solver_model = solver_model
        self.baseline_id = baseline_id
        self.skip_d3 = skip_d3
        self.verify_model = verify_model
        self._last_build_log: str = ""
        self._last_health_log: str = ""
        self._last_health_error: Optional[Exception] = None
        self._last_health_tools_empty: bool = False
        if not skip_d3 and not LLM_API_KEY:
            raise ValueError("Set LLM_API_KEY in the repository-root .env before full evaluation")
        self.docker_client = docker.from_env()
        self.openai_client = openai.AsyncOpenAI(
            api_key=LLM_API_KEY,
            base_url=LLM_BASE_URL,
        ) if LLM_API_KEY else None
        self.embedding_engine = EmbeddingEngine()

    def find_free_port(self) -> int:
        with closing(socket.socket(socket.AF_INET, socket.SOCK_STREAM)) as s:
            s.bind(("", 0))
            s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            return s.getsockname()[1]

    # --- D1: Build & Health ---
    def build_image(self, sample: Dict[str, Any]) -> Tuple[bool, str, Optional[float]]:
        """
        Clone repo, assemble build context, build Docker image.
        Returns (success, image_tag, size_mb).
        """
        sample_id = sample["sample_id"]
        repo_info = sample["repo_info"]
        submission_dir = os.path.join(SUBMISSIONS_DIR, self.baseline_id, sample_id)
        self._last_build_log = ""

        # Check submission exists
        if not os.path.exists(submission_dir):
            logger.warning("  No submission found at %s", submission_dir)
            self._last_build_log = "missing_submission"
            return False, "", None

        required_files = ["server.py", "Dockerfile"]
        for f in required_files:
            if not os.path.exists(os.path.join(submission_dir, f)):
                logger.warning("  Missing required file: %s", f)
                self._last_build_log = f"missing_file:{f}"
                return False, "", None

        image_tag = f"mcp-bench-eval:{self.baseline_id}--{sample_id}"

        # Build context on data disk (same device as repo cache → enables hardlinks)
        _build_root = os.path.join(REPO_CACHE_ROOT, ".build_tmp")
        os.makedirs(_build_root, exist_ok=True)
        build_dir = tempfile.mkdtemp(prefix=f"mcp-bench-{sample_id}-", dir=_build_root)
        try:
            # Clone repo into build context (with shared cache)
            repo_dir = os.path.join(build_dir, "repo")
            clone_repo(repo_info["url"], repo_info["commit_sha"], repo_dir, sample_id=sample_id)

            # Copy submission files to build dir
            for item in os.listdir(submission_dir):
                if item == "llm_output.md":
                    continue
                src = os.path.join(submission_dir, item)
                dst = os.path.join(build_dir, item)
                if os.path.isfile(src):
                    shutil.copy2(src, dst)

            # Build Docker image (timeout 600s = 10 min)
            logger.info("  Building image: %s...", image_tag)
            try:
                result = subprocess.run(
                    ["docker", "build", "-t", image_tag, "."],
                    cwd=build_dir,
                    capture_output=True,
                    text=True,
                    timeout=EVALUATION_BUILD_TIMEOUT,
                )
            except subprocess.TimeoutExpired:
                self._last_build_log = "Docker build timed out after 600 seconds"
                logger.error("  Build TIMED OUT (>600s)")
                subprocess.run(["docker", "rmi", "-f", image_tag],
                               capture_output=True, timeout=30)
                return False, image_tag, None

            if result.returncode != 0:
                self._last_build_log = result.stderr[-2000:]
                logger.error("  Build FAILED:\n%s", result.stderr[-500:])
                return False, image_tag, None

            # Get image size
            img_info = self.docker_client.images.get(image_tag)
            size_mb = round(img_info.attrs["Size"] / (1024 * 1024), 2)
            logger.info("  Build SUCCESS (Size: %s MB)", size_mb)
            return True, image_tag, size_mb

        except Exception as e:
            self._last_build_log = str(e)
            logger.error("  Build error: %s", e)
            return False, image_tag, None
        finally:
            shutil.rmtree(build_dir, ignore_errors=True)

    def _get_container_logs(self, container) -> str:
        """Retrieve container stdout/stderr for diagnostics."""
        if not container:
            return "(no container)"
        try:
            return container.logs(stdout=True, stderr=True).decode(errors="replace")[-3000:]
        except Exception:
            return "(failed to retrieve logs)"

    async def check_d1_health(
        self, image_tag: str, host_port: int,
        required_env: List[Dict[str, str]] = None,
        max_retries: int = 8, initial_wait: float = 5.0,
    ) -> Tuple[bool, Optional[Any], Optional[List[Any]]]:
        """
        Start container, connect via MCP SSE, call list_tools.
        Uses exponential backoff: waits initial_wait before the first attempt,
        then doubles the interval on each retry (5s, 5s, 10s, 20s, …).
        Returns (health_ok, container, tools_list).
        """
        container = None
        self._last_health_log = ""
        self._last_health_error = None
        self._last_health_tools_empty = False
        try:
            env_list = ["PYTHONUNBUFFERED=1"]
            for entry in (required_env or []):
                name = entry["name"]
                value = os.getenv(name)
                if value:
                    env_list.append(f"{name}={value}")
                else:
                    logger.warning("  required_env '%s' not set, container may fail", name)

            container = self.docker_client.containers.run(
                image_tag,
                detach=True,
                ports={"8000/tcp": host_port},
                environment=env_list,
            )

            time.sleep(initial_wait)

            server_url = f"http://localhost:{host_port}/sse"
            last_err: Optional[Exception] = None
            wait = initial_wait

            for attempt in range(1, max_retries + 1):
                # Fast-fail: if container already exited, no point retrying
                container.reload()
                if container.status in ("exited", "dead"):
                    logs = self._get_container_logs(container)
                    self._last_health_log = logs
                    logger.error("    Container exited before health check (status=%s)", container.status)
                    logger.error("    Container logs:\n%s", logs)
                    return False, container, None

                try:
                    async with sse_client(server_url) as (read, write):
                        async with ClientSession(read, write) as session:
                            await session.initialize()
                            tools_result = await session.list_tools()
                            tools = tools_result.tools
                            if tools and len(tools) > 0:
                                logger.info("    Health check passed on attempt %d/%d", attempt, max_retries)
                                return True, container, tools
                            else:
                                self._last_health_tools_empty = True
                                logger.warning("    list_tools returned empty on attempt %d/%d", attempt, max_retries)
                                return False, container, []
                except Exception as e:
                    last_err = e
                    if attempt < max_retries:
                        logger.info("    Attempt %d/%d failed (%s), retrying in %.0fs...", attempt, max_retries, e, wait)
                        time.sleep(wait)
                        wait = min(wait * 2, 60)

            logs = self._get_container_logs(container)
            self._last_health_log = logs
            self._last_health_error = last_err
            logger.error("    D1 Health check failed after %d attempts: %s", max_retries, last_err)
            logger.error("    Container logs:\n%s", logs)
            return False, container, None

        except Exception as e:
            logs = self._get_container_logs(container)
            self._last_health_log = logs
            self._last_health_error = e
            logger.error("    D1 Health check failed: %s", e)
            logger.error("    Container logs:\n%s", logs)
            return False, container, None

    def cleanup_image(self, image_tag: str):
        """Remove Docker image, build cache and dangling images after evaluation."""
        if image_tag:
            try:
                self.docker_client.images.remove(image_tag, force=True)
                logger.info("  Cleaned up image: %s", image_tag)
            except Exception:
                pass
        try:
            self.docker_client.images.prune(filters={"dangling": True})
            pass  # Do not prune unrelated host-wide Docker build caches.
            logger.info("  Pruned dangling images and build cache.")
        except Exception:
            pass

    # --- D3: Agent Loop ---
    async def run_agent_loop(
        self, session: ClientSession, task: Dict[str, Any], tools: List[Any]
    ) -> Dict[str, Any]:
        """Core Agent Loop: Think -> Act -> Observe.  Returns rich process metrics."""
        tool_names = [t.name for t in tools]
        messages = [
            {
                "role": "system",
                "content": (
                    "You are a helpful assistant. Use the provided tools to solve the user's request. "
                    "Always reply in English."
                ),
            },
            {"role": "user", "content": task["intent"]},
        ]

        openai_tools = []
        for tool in tools:
            openai_tools.append({
                "type": "function",
                "function": {
                    "name": tool.name,
                    "description": tool.description or "",
                    "parameters": tool.inputSchema,
                },
            })

        turns = 0
        max_turns = 10
        total_calls = 0
        successful_calls = 0
        error_count = 0
        retry_count = 0
        first_tool_name: Optional[str] = None
        call_log: List[Dict[str, Any]] = []
        prev_had_error = False

        try:
            while turns < max_turns:
                turns += 1
                logger.info("    Agent Turn %d...", turns)

                response = await self.openai_client.chat.completions.create(
                    model=self.solver_model,
                    messages=messages,
                    tools=openai_tools if openai_tools else None,
                    tool_choice="auto" if openai_tools else None,
                    temperature=0.0,
                    seed=42,
                )

                message = response.choices[0].message
                messages.append(message)

                if not message.tool_calls:
                    break

                if prev_had_error:
                    retry_count += 1
                prev_had_error = False

                for tool_call in message.tool_calls:
                    fn_name = tool_call.function.name
                    total_calls += 1
                    if first_tool_name is None:
                        first_tool_name = fn_name
                    logger.info("      Calling: %s", fn_name)
                    call_entry = {"tool": fn_name, "turn": turns, "success": False,
                                  "args": {}, "result": ""}
                    try:
                        args = json.loads(tool_call.function.arguments)
                        call_entry["args"] = args
                        result = await session.call_tool(fn_name, arguments=args)

                        tool_output = result.content[0].text if result.content else ""
                        call_entry["result"] = tool_output[:4000]
                        is_error = result.isError or "error" in tool_output.lower()[:200]
                        if is_error:
                            error_count += 1
                            prev_had_error = True
                            logger.warning("      Tool error: %s...", tool_output[:80])
                        else:
                            successful_calls += 1
                            call_entry["success"] = True

                        messages.append({
                            "role": "tool",
                            "tool_call_id": tool_call.id,
                            "content": tool_output,
                        })
                    except Exception as e:
                        error_count += 1
                        prev_had_error = True
                        error_msg = f"Error executing tool: {str(e)}"
                        call_entry["result"] = error_msg
                        logger.error("      Exception: %s", error_msg)
                        messages.append({
                            "role": "tool",
                            "tool_call_id": tool_call.id,
                            "content": error_msg,
                        })
                    call_log.append(call_entry)

            final_answer = message.content if message and not message.tool_calls else "Error: Max turns reached"
            return {
                "final_answer": final_answer or "",
                "turns": turns,
                "errors": error_count,
                "total_calls": total_calls,
                "successful_calls": successful_calls,
                "tool_call_success_rate": round(successful_calls / total_calls, 4) if total_calls else 0.0,
                "first_tool_name": first_tool_name,
                "retry_count": retry_count,
                "call_log": call_log,
            }

        except Exception as e:
            logger.error("    Agent System Error: %s", e)
            return {
                "final_answer": str(e), "turns": turns, "errors": error_count + 1,
                "total_calls": total_calls, "successful_calls": successful_calls,
                "tool_call_success_rate": 0.0,
                "first_tool_name": first_tool_name, "retry_count": retry_count,
                "call_log": call_log,
            }

    # --- Main Task Runner ---
    async def run_task(self, task: Dict[str, Any]) -> Dict[str, Any]:
        sample_id = task["sample_id"]
        logger.info("\n" + "=" * 60)
        logger.info("Task: %s | Baseline: %s", sample_id, self.baseline_id)
        logger.info("=" * 60)

        metrics: Dict[str, Any] = {"sample_id": sample_id}
        host_port = self.find_free_port()
        container = None
        image_tag = ""

        try:
            # ===================== D1: Gate =====================
            logger.info("\n--- D1: Engineering Gate ---")

            # D1a: Build
            build_ok, image_tag, size_mb = self.build_image(task)
            metrics["d1_build_success"] = build_ok
            metrics["d1_image_size_mb"] = size_mb

            if not build_ok:
                if self._last_build_log == "missing_submission":
                    cat = "missing_submission"
                elif self._last_build_log.startswith("missing_file:"):
                    cat = "missing_file"
                else:
                    cat = D1FailureClassifier.classify_build(self._last_build_log)
                metrics["d1_failure_category"] = cat
                metrics["d1_failure_log"] = self._last_build_log[-500:]
                logger.warning("  GATE FAILED: Build failed [%s]. Skipping D2/D3.", cat)
                self._fill_zeros(metrics)
                return metrics

            # D1b: Service Health
            logger.info("  Starting container on port %d...", host_port)
            required_env = task.get("required_env", [])
            start_time = time.time()
            health_ok, container, tools = await self.check_d1_health(
                image_tag, host_port, required_env=required_env
            )
            startup_latency = time.time() - start_time
            metrics["d1_service_health"] = health_ok
            metrics["d1_startup_latency_s"] = round(startup_latency, 2)
            logger.info("  Service Health: %s (Latency: %ss)", health_ok, metrics['d1_startup_latency_s'])

            if not health_ok:
                cat = D1FailureClassifier.classify_health(
                    self._last_health_log, self._last_health_error, self._last_health_tools_empty,
                )
                metrics["d1_failure_category"] = cat
                metrics["d1_failure_log"] = self._last_health_log[-500:]
                logger.warning("  GATE FAILED: Service unhealthy [%s]. Skipping D2/D3.", cat)
                self._fill_zeros(metrics)
                return metrics

            # ===================== D2: Semantic Alignment =====================
            logger.info("\n--- D2: Interface observations and auxiliary diagnostics ---")
            logger.info("  Tools discovered: %d", len(tools))
            for t in tools:
                schema = t.inputSchema or {}
                param_names = list(schema.get("properties", {}).keys())
                logger.info("    - %s(%s)", t.name, ", ".join(param_names))

            # Store raw tool schemas for offline analysis
            metrics["d2_tool_schemas"] = MetricCalculator.serialize_tools(tools)

            # D2-aux: embedding-based semantic alignment (reference-based, auxiliary only)
            # NOT included in D2 total score — kept for diagnostic analysis
            d2_result = MetricCalculator.evaluate_d2(
                tools, task.get("ground_truth", {}), self.embedding_engine
            )
            metrics["d2_aux_param_recall"] = d2_result["param_recall"]
            metrics["d2_aux_param_precision"] = d2_result["param_precision"]
            metrics["d2_aux_capability_similarity"] = d2_result["capability_similarity"]
            metrics["d2_aux_tool_count"] = d2_result["tool_count"]
            metrics["d2_aux_total_param_count"] = d2_result["total_param_count"]
            metrics["d2_aux_empty_tool_ratio"] = d2_result["empty_tool_ratio"]
            metrics["d2_aux_matched_pairs"] = d2_result["matched_pairs"]

            logger.info("\n--- D2-aux: Semantic Alignment (reference-based, not in D2 score) ---")
            logger.info("  Param Recall:  %s", d2_result['param_recall'])
            logger.info("  Param Precision: %s", d2_result['param_precision'])
            logger.info("  Capability Sim: %s", d2_result['capability_similarity'])
            if d2_result["matched_pairs"]:
                logger.info("  Matched pairs:")
                for mp in d2_result["matched_pairs"]:
                    logger.info("    %s <-> %s (sim=%s)", mp['golden'], mp['generated'], mp['similarity'])

            # Tool-definition analysis: TSS and ACS
            goe_result = MetricCalculator.evaluate_goe(tools)
            metrics.update(goe_result)
            logger.info("\n--- Usability: tool-definition analysis ---")
            logger.info("  Tool Selection Support: %s", goe_result['goe_tool_selection_support'])
            logger.info("    desc_coverage=%s  informativeness=%s  distinguishability=%s",
                        goe_result['goe_tool_desc_coverage'],
                        goe_result['goe_tool_desc_informativeness'],
                        goe_result['goe_tool_desc_distinguishability'])
            logger.info("  Arg Construction Support: %s", goe_result['goe_arg_construction_support'])
            logger.info("    param_desc=%s  type=%s  constraint=%s  required=%s",
                        goe_result['goe_param_desc_coverage'],
                        goe_result['goe_param_type_coverage'],
                        goe_result['goe_constraint_richness'],
                        goe_result['goe_required_clarity'])

            # Active probing: RI and EFQ
            logger.info("\n--- Usability: active probing ---")
            server_url = f"http://localhost:{host_port}/sse"
            try:
                async with sse_client(server_url) as (read, write):
                    async with ClientSession(read, write) as gov_session:
                        await gov_session.initialize()
                        gov_tools = (await gov_session.list_tools()).tools
                        gov_result = await MetricCalculator.evaluate_gov(gov_session, gov_tools)
                        metrics.update(gov_result)
                        logger.info("  Result Interpretability: %s", gov_result['gov_result_interpretability'])
                        logger.info("    return_desc=%s  structured=%s",
                                    gov_result['gov_return_desc_coverage'],
                                    gov_result['gov_response_structure_rate'])
                        logger.info("  Error Feedback Quality: %s", gov_result['gov_error_recoverability'])
                        logger.info("    err_handled=%s  err_specific=%s",
                                    gov_result['gov_error_handling_rate'],
                                    gov_result['gov_error_specificity'])
            except Exception as e:
                logger.warning("  Interface probing failed: %s", e)
                metrics.update(MetricCalculator._gov_defaults())

            # ===================== D3: End-to-End Utility =====================
            logger.info("\n--- D3: End-to-End Utility ---")
            if self.skip_d3:
                logger.info("  Skipped (--skip-d3 flag).")
                metrics["d3_pass"] = False
                metrics["d3_method"] = "skipped"
                metrics["d3_turns"] = 0
                metrics["d3_errors"] = 0
            elif not LLM_API_KEY:
                logger.warning("  No LLM_API_KEY, skipping D3.")
                metrics["d3_pass"] = False
                metrics["d3_method"] = "skipped"
                metrics["d3_turns"] = 0
                metrics["d3_errors"] = 0
            else:
                # Need to reconnect to the MCP service for the agent loop
                server_url = f"http://localhost:{host_port}/sse"
                async with sse_client(server_url) as (read, write):
                    async with ClientSession(read, write) as session:
                        await session.initialize()
                        tools_result = await session.list_tools()

                        logger.info("  Starting Solver Agent...")
                        agent_res = await self.run_agent_loop(session, task["task"], tools_result.tools)

                        final_answer = agent_res.get("final_answer", "")
                        logger.info("  Final Answer: %s%s", final_answer[:200], "..." if len(final_answer) > 200 else "")

                        d3_result = await MetricCalculator.evaluate_d3(
                            agent_res, task.get("evaluation_criteria", {}),
                            task_intent=task.get("task", {}).get("intent", ""),
                            ground_truth=task.get("ground_truth", {}),
                            verify_model=self.verify_model,
                        )
                        metrics["d3_pass"] = d3_result["pass"]
                        metrics["d3_method"] = d3_result["method"]
                        metrics["d3_llm_verdict"] = d3_result.get("llm_verdict", "")
                        metrics["d3_turns"] = d3_result["turns"]
                        metrics["d3_errors"] = d3_result["errors"]
                        metrics["d3_total_calls"] = d3_result["total_calls"]
                        metrics["d3_successful_calls"] = d3_result["successful_calls"]
                        metrics["d3_tool_call_success_rate"] = d3_result["tool_call_success_rate"]
                        metrics["d3_first_tool_correct"] = d3_result["first_tool_correct"]
                        metrics["d3_first_tool_name"] = d3_result.get("first_tool_name")
                        metrics["d3_retry_count"] = d3_result["retry_count"]

                        logger.info("  Pass: %s (method=%s, turns=%d, calls=%d/%d, retries=%d, first_correct=%s)",
                                    d3_result['pass'], d3_result['method'], d3_result['turns'],
                                    d3_result['successful_calls'], d3_result['total_calls'],
                                    d3_result['retry_count'], d3_result['first_tool_correct'])
                        if d3_result.get("llm_verdict"):
                            logger.info("  LLM Verdict: %s", d3_result['llm_verdict'])

            # AMQ-Bench hierarchical equal-weight aggregation from full-precision observations.
            scores = _amq_score(metrics)
            if self.skip_d3 and scores['A']:
                scores['V'] = None
                scores['Q'] = None
            metrics.update(scores)
            metrics['d2_score'] = scores['U'] if scores['U'] is not None else 0.0
            metrics['meb_score'] = scores['Q']  # compatibility alias; see scoring.py
            metrics['scoring_version'] = 'amq-bench-hierarchical-equal-binary-v1'
            logger.info('TSS=%s ACS=%s RI=%s EFQ=%s', scores['TSS'], scores['ACS'], scores['RI'], scores['EFQ'])
            logger.info('A=%s U=%s V=%s Q=%s',scores['A'],scores['U'],scores['V'],scores['Q'])

            return metrics

        except Exception as e:
            logger.error("  System Error: %s", e)
            metrics["error"] = str(e)
            self._fill_zeros(metrics)
            return metrics
        finally:
            if container:
                try:
                    container.stop()
                    container.remove(force=True)
                except Exception:
                    pass
            self.cleanup_image(image_tag)

    @staticmethod
    def _fill_zeros(metrics: Dict[str, Any]):
        """Record failure outcomes and retain any completed interface measurements."""
        defaults = {
            "d2_aux_param_recall": 0, "d2_aux_param_precision": 0,
            "d2_aux_capability_similarity": 0, "d2_aux_tool_count": 0,
            "d2_aux_total_param_count": 0, "d2_aux_empty_tool_ratio": 1.0,
            "d2_aux_matched_pairs": [], "d2_tool_schemas": [],
            "d2_score": 0,
            "d3_pass": False, "d3_method": "skipped", "d3_llm_verdict": "",
            "d3_turns": 0, "d3_errors": 0, "d3_total_calls": 0,
            "d3_successful_calls": 0, "d3_tool_call_success_rate": 0.0,
            "d3_first_tool_correct": None, "d3_first_tool_name": None,
            "d3_retry_count": 0,
            "meb_score": 0,
        }
        defaults.update(MetricCalculator._goe_defaults())
        defaults.update(MetricCalculator._gov_defaults())
        for k, v in defaults.items():
            metrics.setdefault(k, v)
        a = int(bool(metrics.get("d1_build_success") and metrics.get("d1_service_health")))
        metrics.update(A=a, U=None, V=0, Q=None if a else 0.0,
                       TSS=None, ACS=None, RI=None, EFQ=None,
                       scoring_version="amq-bench-hierarchical-equal-binary-v1")
        metrics["meb_score"] = metrics["Q"]
        if a:
            try:
                measured = _amq_score(metrics)
                metrics.update(measured, d2_score=measured["U"], meb_score=measured["Q"])
            except (KeyError, AssertionError, TypeError):
                metrics["measurement_status"] = "interface_collection_error"

    async def main(self, sample_filter: str = None, benchmark_file: str = BENCHMARK_FILE):
        if not os.path.exists(benchmark_file):
            logger.error("Benchmark file not found: %s", benchmark_file)
            return

        with open(benchmark_file, "r") as f:
            tasks = [json.loads(line) for line in f if line.strip()]

        if sample_filter:
            tasks = [t for t in tasks if t["sample_id"] == sample_filter]

        # Check submissions directory
        submissions_path = os.path.join(SUBMISSIONS_DIR, self.baseline_id)
        if not os.path.exists(submissions_path):
            logger.error("Submissions not found: %s", submissions_path)
            return

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        log_file = os.path.join(LOGS_DIR, f"benchmark_{self.baseline_id}_{timestamp}.log")
        fh = add_file_handler(logger, log_file)

        try:
            logger.info("Baseline ID: %s", self.baseline_id)
            logger.info("Solver Model: %s", self.solver_model)
            logger.info("Loaded %d task(s) from %s", len(tasks), benchmark_file)

            results = []
            for task in tasks:
                res = await self.run_task(task)
                results.append(res)

            # AMQ-Bench summary; N/A distinguishes unmeasured values from zeros.
            logger.info("Approach: %s | AMQ-Bench service-quality summary", self.baseline_id)
            def fmt(value):
                return "N/A" if value is None else f"{100*value:.2f}"
            for r in results:
                logger.info("%s | A=%s U=%s V=%s AQS=%s",
                            r.get("sample_id"), r.get("A"), fmt(r.get("U")),
                            r.get("V"), fmt(r.get("Q")))

            # --- Save results to JSON ---
            os.makedirs(RESULTS_DIR, exist_ok=True)
            result_file = os.path.join(RESULTS_DIR, f"benchmark_{self.baseline_id}_{timestamp}.json")

            output = {
                "metadata": {
                    "timestamp": timestamp,
                    "baseline_id": self.baseline_id,
                    "solver_model": self.solver_model,
                    "verify_model": self.verify_model,
                    "embedding_model": EMBEDDING_MODEL_NAME,
                    "param_similarity_threshold": PARAM_SIMILARITY_THRESHOLD,
                    "scoring_version": "amq-bench-hierarchical-equal-binary-v1",
                    "usability_component_weights": {"TSS": 0.25, "ACS": 0.25, "RI": 0.25, "EFQ": 0.25},
                    "aqs_weights": {"U": 0.5, "V": 0.5},
                    "num_samples": len(tasks),
                },
                "results": results,
            }

            with open(result_file, "w") as f:
                json.dump(output, f, indent=2, ensure_ascii=False)
            logger.info("\nResults saved to: %s", result_file)
            logger.info("Full log saved to: %s", log_file)

        finally:
            logger.removeHandler(fh)
            fh.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="AMQ-Bench: Evaluate MCP services")
    parser.add_argument("--baseline-id", required=True, help="Baseline identifier (submissions/{baseline_id}/)")
    parser.add_argument("--solver-model", default="openai/gpt-5.4",
                        help="LLM model for D3 solver agent (OpenRouter model name)")
    parser.add_argument("--benchmark-file", default=BENCHMARK_FILE, help="Path to benchmark JSONL file")
    parser.add_argument("--sample", default=None, help="Only run specific sample_id")
    parser.add_argument("--skip-d3", action="store_true", help="Skip D3 agent loop (fast D1+D2 only)")
    parser.add_argument("--verify-model", default="openai/gpt-4o-mini",
                        help="LLM model for D3 verification oracle")
    args = parser.parse_args()

    runner = BenchmarkRunner(
        solver_model=args.solver_model, baseline_id=args.baseline_id,
        skip_d3=args.skip_d3, verify_model=args.verify_model,
    )
    asyncio.run(runner.main(sample_filter=args.sample, benchmark_file=args.benchmark_file))
