"""
Baseline: 调用 LLM 自动将代码仓库封装为 MCP 服务。

用法:
    python scripts/run_baseline.py --model google/gemini-2.0-flash-001 --baseline-id claude_v1

环境变量 (.env):
    LLM_API_KEY=your_key_here
    LLM_BASE_URL=https://openrouter.ai/api/v1  (可选，默认 OpenRouter)
"""

import sys
from pathlib import Path as _PackagePath
sys.path.insert(0,str(_PackagePath(__file__).resolve().parents[1]))
from amq_bench.repositories import materialize_snapshot
from amq_bench.generation import run_generation
import argparse
import asyncio
import json
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

import httpx
from dotenv import load_dotenv

load_dotenv(_PackagePath(__file__).resolve().parents[1] / ".env")

BENCHMARK_FILE = "data/amq_bench.jsonl"
SUBMISSIONS_DIR = "submissions"
LLM_API_KEY = os.getenv("LLM_API_KEY")
LLM_BASE_URL = os.getenv("LLM_BASE_URL", "https://openrouter.ai/api/v1")


REPO_CACHE_ROOT = os.getenv("REPO_CACHE_ROOT", os.path.join(os.getcwd(), ".repo_cache"))
REPO_SEARCH_DIRS = [
    REPO_CACHE_ROOT,
]


def _is_valid_repo(path: str) -> bool:
    """Check that path is a usable git repo (has .git/HEAD and at least one file)."""
    if not os.path.isfile(os.path.join(path, ".git", "HEAD")):
        return False
    return any(f for f in os.listdir(path) if not f.startswith("."))


def _find_cached_repo(sample_id: str) -> str | None:
    for base in REPO_SEARCH_DIRS:
        for sub in [sample_id, os.path.join(sample_id, "source"),
                     os.path.join(sample_id, "cursor_work", "repo")]:
            path = os.path.join(base, sub)
            if _is_valid_repo(path):
                return path
    return None


def clone_repo(url: str, commit_sha: str, dest: str, timeout: int = 300, sample_id: str = ""):
    """Clone repo with shared cache support."""
    if materialize_snapshot(url, commit_sha, dest):
        return
    if sample_id:
        cached = _find_cached_repo(sample_id)
        if cached:
            print(f"  Cache hit: {cached}")
            r = subprocess.run(["cp", "-al", cached, dest], capture_output=True, timeout=120)
            if r.returncode == 0 and _is_valid_repo(dest):
                return
            if os.path.exists(dest):
                shutil.rmtree(dest)
            r = subprocess.run(["cp", "-a", cached, dest], capture_output=True, timeout=300)
            if r.returncode == 0 and _is_valid_repo(dest):
                return
            if os.path.exists(dest):
                shutil.rmtree(dest)
            print(f"  Cache copy failed, falling back to clone")

    print(f"  Cloning {url} @ {commit_sha[:8]}...")
    subprocess.run(["git", "clone", "--quiet", url, dest], check=True, timeout=timeout)
    subprocess.run(["git", "checkout", "--quiet", commit_sha], cwd=dest, check=True, timeout=30)

    if sample_id:
        cache_dir = os.path.join(REPO_CACHE_ROOT, sample_id)
        if not os.path.exists(cache_dir):
            try:
                os.makedirs(os.path.dirname(cache_dir), exist_ok=True)
                subprocess.run(["cp", "-al", dest, cache_dir], capture_output=True, timeout=120)
                if _is_valid_repo(cache_dir):
                    print(f"  Cached to {cache_dir}")
                else:
                    shutil.rmtree(cache_dir, ignore_errors=True)
                    print(f"  Cache copy produced invalid repo, removed")
            except Exception:
                pass


def collect_repo_context(repo_dir: str, max_files: int = 30, max_file_size: int = 8000) -> str:
    """Collect repo file tree and key file contents for LLM context."""
    repo_path = Path(repo_dir)
    lines = []

    # File tree
    lines.append("## File Tree\n```")
    all_files = sorted(repo_path.rglob("*"))
    skip_dirs = {".git", "__pycache__", "node_modules", ".venv", "venv", ".tox", "dist", "build", ".eggs"}
    file_list = []
    for f in all_files:
        if any(sd in f.parts for sd in skip_dirs):
            continue
        rel = f.relative_to(repo_path)
        if f.is_file():
            file_list.append(str(rel))
            lines.append(str(rel))
    lines.append("```\n")

    # Key files content (prioritize: README, setup files, Python source)
    priority_patterns = [
        r"README.*", r"setup\.py", r"setup\.cfg", r"pyproject\.toml",
        r"requirements.*\.txt", r".*\.py",
    ]

    selected = []
    for pattern in priority_patterns:
        for f in file_list:
            if re.match(pattern, Path(f).name, re.IGNORECASE) and f not in selected:
                selected.append(f)
            if len(selected) >= max_files:
                break
        if len(selected) >= max_files:
            break

    for fpath in selected:
        full = repo_path / fpath
        try:
            content = full.read_text(errors="ignore")
            if len(content) > max_file_size:
                content = content[:max_file_size] + "\n... (truncated)"
            lines.append(f"## {fpath}\n```python\n{content}\n```\n")
        except Exception:
            pass

    return "\n".join(lines)


SYSTEM_PROMPT = """你是一个专业的 MCP (Model Context Protocol) 服务封装专家。

你的任务是：给定一个代码仓库的内容，将其封装为一个可运行的 MCP 服务。

要求：
1. 分析仓库代码，识别核心功能
2. 基于原仓库代码（import 并调用原始模块，不要重写逻辑）创建 MCP 服务
3. 使用 Python mcp 库暴露工具 (tools)
4. 工具参数的 name、type、description 必须使用英文
5. 生成完整的 Dockerfile，使服务可通过 Docker 运行在 8000 端口

## Docker 构建目录结构

生成的文件会被放置在如下目录中进行 docker build：

```
build/                  ← Docker build context (构建上下文根目录)
├── Dockerfile          ← 你生成的 Dockerfile
├── requirements.txt    ← 你生成的依赖文件
├── server.py           ← 你生成的 MCP 服务入口
└── repo/               ← 原始仓库代码（完整克隆）
    ├── api/
    ├── src/
    ├── ...             ← 仓库原有的所有文件和目录
    └── requirements.txt
```

因此在 Dockerfile 中引用仓库代码时，路径必须以 `repo/` 为前缀。例如：
- `COPY repo/ /app/repo/` 或 `COPY repo/api/ /app/api/`（取决于 import 路径）
- 不要写 `COPY api/ /app/api/`，因为 `api/` 在构建上下文中不存在，它在 `repo/api/` 下

## 输出格式

你必须严格按以下格式输出三个文件，每个文件用 markdown 代码块包裹并标注文件名：

```server.py
# MCP 服务代码
```

```requirements.txt
# 依赖（只包含服务运行所需的包，不要包含 gradio 等 UI 框架）
```

```Dockerfile
# Docker 构建文件
```

## 注意事项
- MCP 服务使用 SSE 传输，必须监听 0.0.0.0:8000（不是 127.0.0.1）
- server.py 中使用 `from mcp.server.fastmcp import FastMCP` 创建服务，必须传入 host 和 port：`FastMCP("服务名", host="0.0.0.0", port=8000)`，启动时使用 `mcp.run(transport="sse")`
- 不要重新实现原仓库的逻辑，要 import 并调用原始代码
- 确保 Dockerfile 中的 COPY 路径与上述构建目录结构一致"""


async def call_llm(model: str, repo_context: str, intent: str) -> tuple[str, dict]:
    """Call LLM via OpenRouter. Returns (content, usage_dict)."""
    if not LLM_API_KEY:
        raise ValueError("LLM_API_KEY not set in .env")

    user_msg = f"""以下是需要封装的代码仓库内容：

{repo_context}

封装意图：{intent}

请分析仓库代码，将其封装为 MCP 服务。按要求输出 server.py、requirements.txt 和 Dockerfile 三个文件。"""

    async with httpx.AsyncClient(timeout=120) as client:
        resp = await client.post(
            f"{LLM_BASE_URL}/chat/completions",
            headers={"Authorization": f"Bearer {LLM_API_KEY}"},
            json={
                "model": model,
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": user_msg},
                ],
                "temperature": 0.0,
            },
        )
        resp.raise_for_status()
        data = resp.json()
        usage = data.get("usage", {})
        return data["choices"][0]["message"]["content"], usage


def parse_llm_output(text: str) -> dict[str, str]:
    """Parse LLM output to extract file contents from code blocks."""
    files = {}
    # Match ```filename\n...\n``` or ```language:filename\n...\n```
    pattern = r"```(\S+?)\n(.*?)```"
    matches = re.findall(pattern, text, re.DOTALL)

    for label, content in matches:
        content = content.strip()
        # Determine filename from label
        label_lower = label.lower()
        if "server" in label_lower or (label_lower == "python" and "server" not in files):
            files["server.py"] = content
        elif "requirements" in label_lower:
            files["requirements.txt"] = content
        elif "dockerfile" in label_lower or label_lower == "docker":
            files["Dockerfile"] = content

    return files


async def process_sample(sample: dict, model: str, baseline_id: str) -> tuple[bool, dict]:
    """Process a single benchmark sample: clone -> LLM -> save files.
    Returns (success, usage_dict)."""
    sample_id = sample["sample_id"]
    repo_info = sample["repo_info"]
    intent = sample["wrap_intent"]

    output_dir = os.path.join(SUBMISSIONS_DIR, baseline_id, sample_id)
    if os.path.exists(output_dir):
        shutil.rmtree(output_dir)
    os.makedirs(output_dir)

    try:
        with tempfile.TemporaryDirectory() as tmp_dir:
            repo_dir = os.path.join(tmp_dir, "repo")
            clone_repo(repo_info["url"], repo_info["commit_sha"], repo_dir, sample_id=sample_id)

            print("  Collecting repo context...")
            context = collect_repo_context(repo_dir)

        print(f"  Calling LLM ({model})...")
        llm_output, usage = await call_llm(model, context, intent)

        with open(os.path.join(output_dir, "llm_output.md"), "w") as f:
            f.write(llm_output)

        files = parse_llm_output(llm_output)
        if not files.get("server.py") or not files.get("Dockerfile"):
            print("  ERROR: LLM output missing server.py or Dockerfile")
            print(f"  Parsed files: {list(files.keys())}")
            return False, usage

        for fname, content in files.items():
            with open(os.path.join(output_dir, fname), "w") as f:
                f.write(content)
            print(f"  Generated: {fname} ({len(content)} chars)")

        print(f"  Output: {output_dir}")
        return True, usage

    except Exception as e:
        print(f"  ERROR: {e}")
        return False, {}


def _generate_sample(sample, model, baseline_id):
    return asyncio.run(process_sample(sample, model, baseline_id))


def main():
    parser = argparse.ArgumentParser(description="Baseline: LLM-based MCP service generation")
    parser.add_argument("--model", default="openai/gpt-5.4", help="OpenRouter model name")
    parser.add_argument("--baseline-id", required=True, help="Identifier for this baseline run (e.g. claude_v1)")
    parser.add_argument("--benchmark-file", default=BENCHMARK_FILE, help="Path to benchmark JSONL file")
    parser.add_argument("--sample", default=None, help="Only run specific sample_id")
    parser.add_argument("--skip-existing", action="store_true", help="Skip samples with existing submissions")
    parser.add_argument("--skip-l0", action="store_true", help="Skip L0_Infeasible samples")
    args = parser.parse_args()

    if not os.path.exists(args.benchmark_file):
        print(f"Benchmark file not found: {args.benchmark_file}")
        return

    with open(args.benchmark_file, "r") as f:
        samples = [json.loads(line) for line in f if line.strip()]

    if args.sample:
        samples = [s for s in samples if s["sample_id"] == args.sample]

    if args.skip_l0:
        before = len(samples)
        samples = [s for s in samples if s["repo_info"].get("category") != "L0_Infeasible"]
        print(f"Skipped {before - len(samples)} L0_Infeasible samples")

    if args.skip_existing:
        before = len(samples)
        samples = [s for s in samples if not os.path.exists(
            os.path.join(SUBMISSIONS_DIR, args.baseline_id, s["sample_id"], "server.py")
        )]
        print(f"Skipped {before - len(samples)} existing submissions")

    total = len(samples)
    print(f"Model: {args.model}")
    print(f"Baseline ID: {args.baseline_id}")
    print(f"Samples: {total}")

    results = {}
    total_tokens = 0
    success_count = 0
    for idx, sample in enumerate(samples, 1):
        sid = sample["sample_id"]
        print(f"\n{'='*60}")
        print(f"[{idx}/{total}] {sid}")
        print(f"{'='*60}")

        attempt = run_generation(_generate_sample, sample, args.model, args.baseline_id)
        ok, usage = attempt.get("result", [False, {}])
        report_dir = Path(SUBMISSIONS_DIR) / args.baseline_id / sid
        report_dir.mkdir(parents=True, exist_ok=True)
        (report_dir / "generation_status.json").write_text(json.dumps(attempt, indent=2))
        if attempt["status"] != "completed":
            print(f"  {attempt['status']}: {attempt.get('error', '')}")
        sample_tokens = usage.get("total_tokens", 0)
        total_tokens += sample_tokens
        if ok:
            success_count += 1
        results[sid] = ("SUCCESS" if ok else "FAILED", usage)
        print(
            f"  [{idx}/{total}] {'SUCCESS' if ok else 'FAILED'} | "
            f"{sample_tokens:,} tokens | 累计 {success_count}/{idx} 成功"
        )

    print(f"\n{'='*60}")
    print(f"BASELINE RESULTS ({success_count}/{total} 成功) | 总计 {total_tokens:,} tokens")
    print(f"{'='*60}")
    for sid, (status, usage) in results.items():
        tokens = usage.get("total_tokens", 0)
        prompt_t = usage.get("prompt_tokens", 0)
        compl_t = usage.get("completion_tokens", 0)
        print(f"  {sid}: {status}  ({tokens:,} tokens = {prompt_t:,} in + {compl_t:,} out)")
    print(f"\nOutput: submissions/{args.baseline_id}/")
    print(f"Next step: python scripts/run_benchmark.py --baseline-id {args.baseline_id}")


if __name__ == "__main__":
    main()
