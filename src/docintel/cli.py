"""Command-line entry point for local development and retrieval evaluation."""

from __future__ import annotations

import argparse
import json

import uvicorn

from docintel.config import get_settings
from docintel.evaluation import evaluate_retrieval, load_cases
from docintel.service import DocumentService


def main() -> None:
    parser = argparse.ArgumentParser(prog="docintel", description="Document Intelligence & RAG utilities")
    commands = parser.add_subparsers(dest="command", required=True)
    serve = commands.add_parser("serve", help="Run the FastAPI application")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8000)
    evaluate = commands.add_parser("evaluate", help="Evaluate retrieval using a JSONL dataset")
    evaluate.add_argument("dataset")
    evaluate.add_argument("--top-k", type=int, default=5)
    args = parser.parse_args()

    if args.command == "serve":
        uvicorn.run("docintel.api:app", host=args.host, port=args.port, reload=False)
    elif args.command == "evaluate":
        service = DocumentService(get_settings())
        report = evaluate_retrieval(service, load_cases(args.dataset), args.top_k)
        print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
