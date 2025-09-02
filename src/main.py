from __future__ import annotations
import argparse
import asyncio
import csv
import json
import os
from pathlib import Path
from typing import List

import httpx
import yaml
from pydantic import ValidationError

from .schema import AgentRunResult, DEFAULT_PROMPT
from .agent_client import AgentConfig, GenericJSONAgent, SyntaxStudioAgent
from .metrics import GroundTruth, compute_metrics

async def run_for_file(agent_clients: List[GenericJSONAgent], pdf_path: Path, semaphore: asyncio.Semaphore, prompt: str, retries: int = 1) -> List[AgentRunResult]:
    pdf_bytes = pdf_path.read_bytes()

    async def one(client: GenericJSONAgent) -> AgentRunResult:
        attempt = 0
        while True:
            attempt += 1
            async with semaphore:
                res = await client.extract(pdf_bytes=pdf_bytes, filename=pdf_path.name, prompt=prompt)
            if res.success or attempt > retries:
                return res
            await asyncio.sleep(1.5 * attempt)

    return await asyncio.gather(*[one(c) for c in agent_clients])

async def main_async(args):
    # Load ground truth
    print(f"Loading ground truth from: {args.ground_truth}")
    try:
        with open(args.ground_truth, 'r', encoding='utf-8-sig') as f:
            gt_data = json.load(f)
            ground_truth = GroundTruth.model_validate(gt_data)
            print("Ground truth loaded and validated successfully")
    except Exception as e:
        print(f"Error loading ground truth: {e}")
        return

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Agents laden
    cfg_data = yaml.safe_load(Path(args.agents_config).read_text())
    agents_cfg: List[AgentConfig] = []
    for entry in cfg_data["agents"]:
        agents_cfg.append(
            AgentConfig(
                name=entry["name"],
                endpoint=entry["endpoint"],
                api_key_env=entry.get("api_key_env", "GENAI_API_KEY"),  # use api_key_env instead of api_key
                model=entry.get("model", "default"),
                supports_pdf_upload=entry.get("supports_pdf_upload", True),
                send_json_schema=entry.get("send_json_schema", False),
                provider=entry.get("provider", "syntax_studio"),
                pricing=entry.get("pricing"),
            )
        )
    if not agents_cfg:
        raise SystemExit("No agents configured — provide config/agents.yml")

    timeout = httpx.Timeout(connect=30.0, read=180.0, write=180.0, pool=30.0)
    async with httpx.AsyncClient(timeout=timeout) as http:
        agent_clients = []
        for cfg in agents_cfg:
            # cfg.provider aus agents.yml verwenden, falls gesetzt; fallback auf GenericJSONAgent
            if getattr(cfg, "provider", None) == "syntax_studio":
                agent_clients.append(SyntaxStudioAgent(cfg, http))
            else:
                agent_clients.append(GenericJSONAgent(cfg, http))
        sem = asyncio.Semaphore(args.max_concurrent)
        pdf_paths = sorted([p for p in Path(args.input_dir).glob("*.pdf")])

        all_results: List[AgentRunResult] = []
        for pdf in pdf_paths:
            results = await run_for_file(agent_clients, pdf, sem, DEFAULT_PROMPT)
            all_results.extend(results)
            (out_dir / f"{pdf.stem}__results.json").write_text(
                json.dumps([r.model_dump() for r in results], indent=2, ensure_ascii=False)
            )
            print(f"Processed {pdf.name}: {sum(1 for r in results if r.success)}/{len(results)} success")

    # CSV export
    csv_path = out_dir / "benchmark_results.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow([
            "file_name","agent_name","model","success","latency_ms",
            "input_tokens","output_tokens","cost_estimate",
            "invoice_number","invoice_date","total_amount","currency","vendor_name","error",
        ])
        for r in all_results:
            w.writerow([
                r.file_name, r.agent_name, r.model, r.success, r.latency_ms,
                r.input_tokens, r.output_tokens, r.cost_estimate,
                getattr(r.data, "invoice_number", None) if r.data else None,
                getattr(r.data, "invoice_date", None) if r.data else None,
                getattr(r.data, "total_amount", None) if r.data else None,
                getattr(r.data, "currency", None) if r.data else None,
                getattr(r.data, "vendor_name", None) if r.data else None,
                r.error,
            ])
    print(f"Saved CSV to: {csv_path}")

    # Optional: Ground Truth
    if args.ground_truth:
        gt_list: List[GroundTruth] = []
        gt_data = json.loads(Path(args.ground_truth).read_text())
        for item in gt_data:
            try:
                gt_list.append(GroundTruth.model_validate(item))
            except ValidationError as e:
                print(f"Skipping malformed GT entry: {e}")
        metrics = compute_metrics(ground_truth, all_results)
        metrics_path = out_dir / "metrics.json"
        metrics_path.write_text(json.dumps(metrics, indent=2))
        print(f"Saved metrics to: {metrics_path}")

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_dir", required=True, help="Directory with PDFs")
    parser.add_argument("--agents_config", required=True, help="YAML with agent configs")
    parser.add_argument("--out_dir", default="./outputs", help="Output directory")
    parser.add_argument("--gt", "--ground_truth", dest="ground_truth", help="Ground truth JSON")
    parser.add_argument("--max_concurrent", type=int, default=3, help="Max concurrent requests")
    parser.add_argument("--verbose", "-v", action="store_true", help="Enable verbose output")
    return parser.parse_args()

if __name__ == "__main__":
    try:
        asyncio.run(main_async(parse_args()))
    except KeyboardInterrupt:
        print("Interrupted.")
