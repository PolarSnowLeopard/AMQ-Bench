#!/usr/bin/env python3
"""
AMQ-Wrap - 将代码仓库封装为 MCP 服务

用法:
  python amq_wrap/main.py --bench-data data/amq_bench.jsonl \
                         --output-dir submissions/amq-wrap/
"""
import json
import os
import sys

import click

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))

from config import LLMConfig, AgentConfig, default_config
from src.wrapper import MCPWrapper


@click.command()
@click.option("--bench-data", default=None, help="AMQ-Bench JSONL 数据文件路径")
@click.option("--output-dir", required=True, help="输出目录（submissions 格式）")
@click.option("--sample", default=None, help="只处理指定的 sample_id")
@click.option("--repo-url", default=None, help="直接指定仓库 URL（不使用 bench-data 时）")
@click.option("--wrap-intent", default=None, help="封装意图描述（不使用 bench-data 时）")
@click.option("--sample-id", default=None, help="样本 ID（不使用 bench-data 时）")
@click.option("--model", default=None, help="LLM 模型名称（覆盖 config 默认值）")
@click.option(
    "--workspace-base",
    default=None,
    help="工作区根目录（默认 config.py 中 REPO2MCP_WORKSPACE_BASE_DEFAULT / 环境变量）",
)
def main(bench_data, output_dir, sample, repo_url, wrap_intent, sample_id, model, workspace_base):
    """AMQ-Wrap: 将代码仓库封装为 MCP 服务"""

    llm_config = LLMConfig(model=model) if model else LLMConfig()
    agent_config = AgentConfig()

    wb = workspace_base or default_config.sandbox.workspace_base
    wrapper = MCPWrapper(
        llm_config=llm_config,
        output_dir=os.path.abspath(output_dir),
        workspace_base=os.path.abspath(os.path.expanduser(wb)),
        agent_config=agent_config,
    )

    if bench_data:
        if not os.path.exists(bench_data):
            click.echo(f"数据文件不存在: {bench_data}")
            sys.exit(1)

        with open(bench_data, "r", encoding="utf-8") as f:
            samples = [json.loads(line) for line in f if line.strip()]

        if sample:
            samples = [s for s in samples if s["sample_id"] == sample]
            if not samples:
                click.echo(f"未找到样本: {sample}")
                sys.exit(1)

        click.echo(f"模型: {llm_config.model}")
        click.echo(f"样本数: {len(samples)}")
        click.echo(f"输出目录: {output_dir}")
        click.echo(f"工作区根目录: {wrapper.workspace_base}")

        results = {}
        total = len(samples)
        success_count = 0
        total_cost = 0.0
        total_tokens = 0
        for idx, s in enumerate(samples, 1):
            sid = s["sample_id"]
            click.echo(f"\n{'='*60}")
            click.echo(f"[{idx}/{total}] {sid}")
            click.echo(f"{'='*60}")
            result = wrapper.run(
                repo_url=s["repo_info"]["url"],
                wrap_intent=s["wrap_intent"],
                sample_id=sid,
                commit_sha=s["repo_info"].get("commit_sha"),
            )
            status = "SUCCESS" if result["success"] else f"FAILED ({result['stage']})"
            usage = result.get("usage", {})
            sample_cost = usage.get("cost", 0)
            sample_tokens = usage.get("total_tokens", 0)
            total_cost += sample_cost
            total_tokens += sample_tokens
            results[sid] = (status, sample_cost, sample_tokens)
            if result["success"]:
                success_count += 1
            click.echo(
                f"[{idx}/{total}] {sid}: {status} | ${sample_cost:.4f} | "
                f"累计 {success_count}/{idx} 成功, ${total_cost:.4f}"
            )

        click.echo(f"\n{'='*60}")
        click.echo(f"汇总 ({success_count}/{total} 成功) | 总计 ${total_cost:.4f}, {total_tokens:,} tokens")
        click.echo(f"{'='*60}")
        for sid, (status, cost, tokens) in results.items():
            click.echo(f"  {sid}: {status}  (${cost:.4f}, {tokens:,} tokens)")

    elif repo_url and wrap_intent:
        sid = sample_id or "manual_sample"
        result = wrapper.run(
            repo_url=repo_url,
            wrap_intent=wrap_intent,
            sample_id=sid,
        )
        usage = result.get("usage", {})
        click.echo(
            f"\n结果: {'SUCCESS' if result['success'] else 'FAILED'} | "
            f"${usage.get('cost', 0):.4f}, {usage.get('total_tokens', 0):,} tokens, "
            f"{usage.get('calls', 0)} 次调用"
        )

    else:
        click.echo("请指定 --bench-data 或同时指定 --repo-url 和 --wrap-intent")
        sys.exit(1)


if __name__ == "__main__":
    main()
