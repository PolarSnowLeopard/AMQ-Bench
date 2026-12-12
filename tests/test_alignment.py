"""Offline configuration, score, and timeout regression checks."""
import ast
import asyncio
from dataclasses import dataclass
import importlib.util
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time
from types import ModuleType, SimpleNamespace
from unittest import TestCase, mock

from amq_bench.generation import run_generation
from amq_bench.scoring import score_record

ROOT = Path(__file__).resolve().parents[1]


def descendant_writer(path):
    child = subprocess.Popen([sys.executable, "-c",
                      "import time,pathlib,sys; time.sleep(.5); pathlib.Path(sys.argv[1]).touch()",
                      path])
    child.wait()
    time.sleep(3)


def extracted(name, path, namespace):
    tree = ast.parse(path.read_text())
    node = next(n for n in tree.body if getattr(n, "name", None) == name)
    future = ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0)
    exec(compile(ast.fix_missing_locations(ast.Module(body=[future, node], type_ignores=[])),
                 str(path), "exec"), namespace)
    return namespace[name]


class AlignmentTests(TestCase):
    def test_generation_keeps_result_and_records_one_budget(self):
        result = run_generation(sum, [2, 3], budget=2)
        self.assertEqual(result["status"], "completed")
        self.assertEqual(result["result"], 5)
        self.assertEqual(result["budget_s"], 2)

    def test_generation_deadline_terminates_descendants(self):
        with tempfile.TemporaryDirectory() as tmp:
            marker = Path(tmp) / "late-result"
            result = run_generation(descendant_writer, str(marker), budget=.2)
            self.assertEqual(result["status"], "timeout")
            self.assertLess(result["elapsed_s"], 1.5)
            time.sleep(.6)
            self.assertFalse(marker.exists())

    def test_generation_worker_errors_are_reported(self):
        result = run_generation(int, "not-a-number", budget=2)
        self.assertEqual(result["status"], "error")
        self.assertIn("ValueError", result["error"])

    def test_shared_api_configuration_and_legacy_fallback(self):
        dotenv = ModuleType("dotenv")
        dotenv.load_dotenv = mock.Mock()
        spec = importlib.util.spec_from_file_location("_amq_config_test", ROOT / "amq_wrap/config.py")
        config = importlib.util.module_from_spec(spec)
        with mock.patch.dict(sys.modules, {"dotenv": dotenv, spec.name: config}):
            with mock.patch.dict(os.environ, {"LLM_API_KEY": "test-key",
                                 "LLM_BASE_URL": "https://example.invalid/v1"}, clear=True):
                spec.loader.exec_module(config)
                for model in ["openrouter/openai/gpt-5.4", "openrouter/openai/gpt-4o", "openai/gpt-5.4"]:
                    llm = config.LLMConfig(model=model)
                    self.assertEqual(llm.api_key, "test-key")
                    self.assertEqual(llm.api_base, "https://example.invalid/v1")
                self.assertEqual(dotenv.load_dotenv.call_args_list[0].args[0], ROOT / ".env")
            with mock.patch.dict(os.environ, {"OPENROUTER_API_KEY": "provider-key"}, clear=True):
                self.assertEqual(config.LLMConfig().api_key, "provider-key")
            with mock.patch.dict(os.environ, {"AMQ_WRAP_MODEL": "openrouter/openai/gpt-4o"}, clear=True):
                self.assertEqual(config.LLMConfig().model, "openrouter/openai/gpt-4o")

    def test_context_file_limit_across_priority_groups(self):
        collect = extracted("collect_repo_context", ROOT / "scripts/run_baseline.py",
                            {"Path": Path, "re": re})
        with tempfile.TemporaryDirectory() as tmp:
            for name in ["README.md", "setup.py", "pyproject.toml", "requirements.txt", "a.py"]:
                (Path(tmp) / name).write_text("content")
            context = collect(tmp, max_files=2)
            self.assertEqual(context.count("```python\n"), 2)

    def test_displayed_components_match_final_scoring(self):
        calculator = extracted("MetricCalculator", ROOT / "scripts/run_benchmark.py",
                               {"re": re, "json": json, "PARAM_SIMILARITY_THRESHOLD": .5})
        tools = [SimpleNamespace(description="Return results.\nArgs:\n    x: Input value.",
                                 inputSchema={"properties": {"x": {"type": "integer", "minimum": 1}}})]
        measured = calculator.evaluate_goe(tools)
        record = dict(d1_build_success=True, d1_service_health=True, d3_pass=False,
                      d2_tool_schemas=[vars(t) for t in tools],
                      gov_probe_details=[{"structured": True, "error_handled": True, "error_specific": True}])
        result = score_record(record)
        self.assertEqual(measured["goe_tool_selection_support"], round(result["TSS"], 4))
        self.assertEqual(measured["goe_arg_construction_support"], round(result["ACS"], 4))

    def test_unsuccessful_verification_is_zero(self):
        base = dict(d1_build_success=True, d1_service_health=True,
                    d2_tool_schemas=[{"description": "Return result", "inputSchema": {}}],
                    gov_probe_details=[{"structured": True}])
        for method, passed in [("verify_script", False), ("none", None), ("error", False)]:
            result = score_record(dict(base, d3_method=method, d3_pass=passed))
            self.assertEqual(result["V"], 0)
            self.assertEqual(result["Q"], result["U"] / 2)

    def test_missing_script_cannot_pass_by_keyword_or_standalone_judge(self):
        calculator = extracted("MetricCalculator", ROOT / "scripts/run_benchmark.py",
                               {"re": re, "json": json, "LLM_API_KEY": "offline-test",
                                "PARAM_SIMILARITY_THRESHOLD": .5})
        verifier = mock.AsyncMock(return_value={"passed": True, "verdict": "PASS"})
        with mock.patch.object(calculator, "verify_with_llm", verifier):
            result = asyncio.run(calculator.evaluate_d3(
                {"final_answer": "matching keyword"}, {"keywords": ["matching"]}))
        self.assertFalse(result["pass"])
        self.assertEqual(result["method"], "none")
        verifier.assert_not_awaited()

    def test_script_first_and_conditional_verification(self):
        # Synthetic assertions and a mocked verifier only; no dataset code or API calls.
        cases = [
            ("assert True", "answer", "offline-test", True, "verify_script", 0),
            ("assert False", "answer", "offline-test", True, "verify_script+llm_verify", 1),
            ("assert False", "answer", "offline-test", False, "verify_script", 1),
            ("assert False", "", "offline-test", False, "verify_script", 0),
            ("assert False", "answer", "", False, "verify_script", 0),
        ]
        for script, answer, api_key, judge_pass, expected_method, calls in cases:
            with self.subTest(script=script, answer=answer, api_key=bool(api_key), judge_pass=judge_pass):
                calculator = extracted("MetricCalculator", ROOT / "scripts/run_benchmark.py",
                                       {"re": re, "json": json, "LLM_API_KEY": api_key,
                                        "PARAM_SIMILARITY_THRESHOLD": .5})
                verifier = mock.AsyncMock(return_value={"passed": judge_pass, "verdict": "mock"})
                with mock.patch.object(calculator, "verify_with_llm", verifier):
                    result = asyncio.run(calculator.evaluate_d3(
                        {"final_answer": answer}, {"verify_script": script}))
                self.assertEqual(result["method"], expected_method)
                self.assertEqual(result["pass"], script == "assert True" or (calls > 0 and judge_pass))
                self.assertEqual(verifier.await_count, calls)
