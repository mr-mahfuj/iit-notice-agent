"""Chat with the IIT notice assistant.

    python main.py                       # interactive
    python main.py "When is the MSSE fee deadline?" --trace
"""
from __future__ import annotations

import argparse
import json
import sys

from config import configure_logging, load_settings
from llm import ModelError, OllamaClient
from loop import run_agent
from prompts import build_system_prompt
from records import append_record, build_record, new_run_id
from tools import build_registry


def main() -> int:
    parser = argparse.ArgumentParser(description="IIT notice assistant")
    parser.add_argument("question", nargs="?", help="ask one question and exit")
    parser.add_argument("--trace", action="store_true", help="print the tool calls and observations")
    args = parser.parse_args()

    settings = load_settings()
    configure_logging(settings.results_dir)
    model = OllamaClient(settings.ollama_host, settings.model_name, settings.temperature,
                         settings.num_ctx, settings.seed, settings.model_timeout_s)
    try:
        model.check()
    except ModelError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    log_path = settings.results_dir / "chat_runs.jsonl"

    def ask(question: str) -> None:
        registry = build_registry(settings.notices_path, settings.timezone, settings.fixed_now)
        system_prompt = build_system_prompt(registry)
        result = run_agent(question, model, registry, settings.max_steps, settings.max_retries, system_prompt)
        record = build_record("adhoc", new_run_id(), result,
                              settings.input_price_per_mtok, settings.output_price_per_mtok, question=question)
        append_record(log_path, record)
        if args.trace:
            for entry in result.trace:
                print("  trace:", json.dumps(entry, ensure_ascii=False)[:500])
        if result.status == "completed":
            final = result.final_answer
            print(f"\n{final['answer']}")
            print(f"  notices: {', '.join(final['notice_ids']) or '-'} | date: {final['date']}\n")
        else:
            print(f"\nSorry, I could not answer that (status: {result.status}).\n")

    if args.question:
        ask(args.question)
        return 0
    print(f"IIT Notice Assistant ({settings.model_name}). Type a question, or 'exit' to quit.")
    while True:
        try:
            question = input("you> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return 0
        if question.lower() in {"exit", "quit"}:
            return 0
        if question:
            ask(question)


if __name__ == "__main__":
    sys.exit(main())
