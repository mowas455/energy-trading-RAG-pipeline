#!/usr/bin/env python3
"""
Command-line interface for Energy Trading RAG system.
"""

import argparse
import sys
from openai import OpenAI
from embeddings import DocumentProcessor, VectorStore
from scraper import EnergyWebScraper
from config import settings


def format_answer(query: str, answer: str, sources: list):
    """Format the answer with sources for CLI output."""
    output = []
    output.append("\n" + "=" * 80)
    output.append(f"QUERY: {query}")
    output.append("=" * 80)
    output.append(f"\nANSWER:\n{answer}\n")
    output.append("-" * 80)
    output.append("SOURCES:")

    for i, source in enumerate(sources, 1):
        output.append(f"\n{i}. {source['source']}")
        output.append(f"   URL: {source['url']}")
        output.append(f"   Relevance: {source['score']:.3f}")
        output.append(f"   Snippet: {source['text'][:150]}...")

    output.append("=" * 80 + "\n")
    return "\n".join(output)


def query_command(args):
    """Handle query command."""
    print("Initializing RAG system...")

    processor = DocumentProcessor()
    vector_store = VectorStore()
    openai_client = OpenAI(api_key=settings.openai_api_key)

    query = args.query

    # Generate query embedding
    print(f"Processing query: {query}")
    query_embedding = processor.create_embeddings([query])[0]

    # Search vector store
    print("Searching knowledge base...")
    results = vector_store.query(query_embedding, top_k=args.top_k)

    if not results:
        print("\nNo relevant information found in the knowledge base.")
        print("Try running 'python cli.py index' to populate the database first.")
        sys.exit(1)

    # Build context
    context_parts = []
    for i, result in enumerate(results, 1):
        context_parts.append(
            f"[Source {i}: {result['source']}]\n{result['text']}\n"
        )

    context = "\n".join(context_parts)

    # Generate answer
    print("Generating answer...")

    system_prompt = """You are an expert assistant for energy trading and electricity markets.
Answer questions based on the provided context. If the context doesn't contain enough information
to fully answer the question, say so and provide what information is available.
Be concise and cite your sources."""

    user_prompt = f"""Context:
{context}

Question: {query}

Please provide a clear, accurate answer based on the context above."""

    response = openai_client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
        ],
        max_tokens=args.max_tokens,
        temperature=0.7
    )

    answer = response.choices[0].message.content

    # Display formatted output
    print(format_answer(query, answer, results))


def index_command(args):
    """Handle index command to scrape and index documents."""
    print("Starting indexing process...")

    # Scrape documents
    print("\n1. Scraping energy websites...")
    scraper = EnergyWebScraper()
    documents = scraper.scrape_all()

    if not documents:
        print("No documents scraped. Exiting.")
        sys.exit(1)

    print(f"\n✓ Scraped {len(documents)} documents")

    # Process documents
    print("\n2. Processing and chunking documents...")
    processor = DocumentProcessor()
    chunks = processor.process_documents(documents)

    print(f"✓ Created {len(chunks)} chunks")

    # Upload to Pinecone
    print("\n3. Uploading to Pinecone...")
    vector_store = VectorStore()
    vector_store.create_index()
    vector_store.upsert_chunks(chunks)

    print("\n✓ Indexing complete!")
    print(f"Total documents indexed: {len(documents)}")
    print(f"Total chunks created: {len(chunks)}")


def interactive_command(args):
    """Handle interactive mode."""
    print("=" * 80)
    print("Energy Trading RAG - Interactive Mode")
    print("=" * 80)
    print("Type your questions or 'quit' to exit.\n")

    processor = DocumentProcessor()
    vector_store = VectorStore()
    openai_client = OpenAI(api_key=settings.openai_api_key)

    while True:
        try:
            query = input("\nYour question: ").strip()

            if query.lower() in ['quit', 'exit', 'q']:
                print("Goodbye!")
                break

            if not query:
                continue

            # Process query
            query_embedding = processor.create_embeddings([query])[0]
            results = vector_store.query(query_embedding, top_k=5)

            if not results:
                print("\nNo relevant information found.")
                continue

            # Build context and generate answer
            context_parts = [f"[{r['source']}]\n{r['text']}\n" for r in results]
            context = "\n".join(context_parts)

            system_prompt = """You are an expert assistant for energy trading and electricity markets.
Answer questions based on the provided context concisely."""

            user_prompt = f"Context:\n{context}\n\nQuestion: {query}"

            response = openai_client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt}
                ],
                max_tokens=500,
                temperature=0.7
            )

            answer = response.choices[0].message.content
            print(f"\nAnswer: {answer}")
            print(f"\n(Based on {len(results)} sources)")

        except KeyboardInterrupt:
            print("\n\nGoodbye!")
            break
        except Exception as e:
            print(f"\nError: {str(e)}")


def main():
    parser = argparse.ArgumentParser(
        description="Energy Trading RAG CLI",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Index documents first
  python cli.py index

  # Query the system
  python cli.py query "What are current Ireland electricity prices?"

  # Interactive mode
  python cli.py interactive
        """
    )

    subparsers = parser.add_subparsers(dest='command', help='Available commands')

    # Query command
    query_parser = subparsers.add_parser('query', help='Query the energy trading knowledge base')
    query_parser.add_argument('query', type=str, help='Your question')
    query_parser.add_argument('--top-k', type=int, default=5, help='Number of sources to retrieve')
    query_parser.add_argument('--max-tokens', type=int, default=500, help='Maximum tokens in response')
    query_parser.set_defaults(func=query_command)

    # Index command
    index_parser = subparsers.add_parser('index', help='Scrape and index energy websites')
    index_parser.set_defaults(func=index_command)

    # Interactive command
    interactive_parser = subparsers.add_parser('interactive', help='Start interactive Q&A session')
    interactive_parser.set_defaults(func=interactive_command)

    args = parser.parse_args()

    if not args.command:
        parser.print_help()
        sys.exit(1)

    # Execute command
    args.func(args)


if __name__ == "__main__":
    main()