#!/usr/bin/env python3
"""
Example script demonstrating the RAG pipeline.
Run this after setting up your .env file.
"""

from scraper import EnergyWebScraper
from embeddings import DocumentProcessor, VectorStore
from openai import OpenAI
from config import settings


def main():
    print("=" * 80)
    print("Energy Trading RAG Pipeline - Example")
    print("=" * 80)

    # Step 1: Scrape documents
    print("\n[1/5] Scraping energy websites...")
    scraper = EnergyWebScraper()
    documents = scraper.scrape_all()
    print(f"✓ Scraped {len(documents)} documents")

    # Step 2: Process documents
    print("\n[2/5] Processing and chunking documents...")
    processor = DocumentProcessor()
    chunks = processor.process_documents(documents)
    print(f"✓ Created {len(chunks)} chunks")

    # Step 3: Upload to Pinecone
    print("\n[3/5] Uploading to Pinecone vector database...")
    vector_store = VectorStore()
    vector_store.create_index()
    vector_store.upsert_chunks(chunks)
    print("✓ Vectors uploaded")

    # Step 4: Query the system
    print("\n[4/5] Querying the system...")
    query = "What are current Ireland electricity prices?"
    print(f"Query: {query}")

    query_embedding = processor.create_embeddings([query])[0]
    results = vector_store.query(query_embedding, top_k=3)

    print(f"✓ Found {len(results)} relevant documents")

    # Step 5: Generate answer
    print("\n[5/5] Generating answer with GPT...")
    openai_client = OpenAI(api_key=settings.openai_api_key)

    context = "\n\n".join([
        f"[{r['source']}]\n{r['text']}"
        for r in results
    ])

    response = openai_client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {
                "role": "system",
                "content": "You are an expert on energy trading and electricity markets."
            },
            {
                "role": "user",
                "content": f"Context:\n{context}\n\nQuestion: {query}\n\nProvide a clear answer."
            }
        ],
        max_tokens=300
    )

    answer = response.choices[0].message.content

    # Display results
    print("\n" + "=" * 80)
    print("RESULT")
    print("=" * 80)
    print(f"\nQuery: {query}")
    print(f"\nAnswer:\n{answer}")
    print("\nSources:")
    for i, result in enumerate(results, 1):
        print(f"\n{i}. {result['source']}")
        print(f"   Score: {result['score']:.3f}")
        print(f"   URL: {result['url']}")

    print("\n" + "=" * 80)
    print("✓ Pipeline completed successfully!")
    print("=" * 80)


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"\n✗ Error: {str(e)}")
        print("\nMake sure you have:")
        print("1. Created a .env file with your API keys")
        print("2. Installed all requirements: pip install -r requirements.txt")
        print("3. Valid OpenAI and Pinecone credentials")