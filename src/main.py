"""CLI entry point for the PDF RAG application."""

from __future__ import annotations

import argparse
import sys

from rich.console import Console
from rich.panel import Panel

from src.config import get_settings
from src.pdf_parser import parse_all_pdfs
from src.services import get_rag_pipeline, get_vector_store, shutdown_services

console = Console()


def cmd_ingest() -> None:
    settings = get_settings()
    console.print("[bold]Parsing PDFs...[/bold]")
    chunks = parse_all_pdfs(
        settings.pdf_dir,
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
    )
    console.print(f"Extracted {len(chunks)} chunks from {settings.pdf_dir}")

    console.print("[bold]Generating embeddings and storing in Qdrant...[/bold]")
    store = get_vector_store(settings)
    store.recreate_collection()
    store.upsert_chunks(chunks)
    console.print("[green]Ingestion complete.[/green]")


def _print_response(response) -> None:
    console.print(Panel(response.answer, title="Answer", border_style="green"))

    if not response.found_in_documents or response.citation is None:
        if response.found_in_documents:
            console.print("[yellow]No citation available.[/yellow]")
        return

    citation = response.citation
    console.print(
        Panel(
            f"[bold]Document:[/bold] {citation.document_name}\n"
            f"[bold]Page:[/bold] {citation.page_number}\n"
            f"[bold]Retrieved Text:[/bold]\n{citation.retrieved_text}",
            title="Source",
            border_style="cyan",
        )
    )


def cmd_ask(question: str) -> None:
    pipeline = get_rag_pipeline()
    response = pipeline.ask(question)
    _print_response(response)


def cmd_chat() -> None:
    pipeline = get_rag_pipeline()

    console.print("[bold]Interactive mode. Type 'exit' to quit.[/bold]")
    while True:
        try:
            question = console.input("\n[bold cyan]Question:[/bold cyan] ").strip()
        except (EOFError, KeyboardInterrupt):
            console.print("\nGoodbye.")
            break

        if not question:
            continue
        if question.lower() in {"exit", "quit"}:
            console.print("Goodbye.")
            break

        response = pipeline.ask(question)
        _print_response(response)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="RAG application for answering questions from PDF documents."
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    subparsers.add_parser("ingest", help="Parse PDFs and load them into Qdrant")

    ask_parser = subparsers.add_parser("ask", help="Ask a single question")
    ask_parser.add_argument("question", type=str, help="Question to ask")

    subparsers.add_parser("chat", help="Start interactive Q&A session")

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    try:
        if args.command == "ingest":
            cmd_ingest()
        elif args.command == "ask":
            cmd_ask(args.question)
        elif args.command == "chat":
            cmd_chat()
    except Exception as exc:
        console.print(f"[red]Error:[/red] {exc}")
        sys.exit(1)
    finally:
        shutdown_services()


if __name__ == "__main__":
    main()
