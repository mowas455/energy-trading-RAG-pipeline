from typing import List, Dict, Tuple
from openai import OpenAI
from pinecone import Pinecone, ServerlessSpec
import tiktoken
from config import settings
import hashlib


class DocumentProcessor:
    """Handle document chunking and embedding generation."""

    def __init__(self):
        self.openai_client = OpenAI(api_key=settings.openai_api_key)
        self.encoding = tiktoken.get_encoding("cl100k_base")
        self.chunk_size = settings.chunk_size
        self.chunk_overlap = settings.chunk_overlap

    def chunk_text(self, text: str, metadata: Dict) -> List[Dict]:
        """Split text into overlapping chunks."""
        # Simple character-based chunking with overlap
        chunks = []
        text_length = len(text)

        if text_length == 0:
            return chunks

        start = 0
        chunk_id = 0

        while start < text_length:
            end = min(start + self.chunk_size, text_length)

            # Try to break at sentence boundaries
            if end < text_length:
                # Look for sentence endings within the last 200 chars
                chunk_text = text[start:end]
                last_period = chunk_text.rfind('. ')
                last_newline = chunk_text.rfind('\n')
                break_point = max(last_period, last_newline)

                if break_point > len(chunk_text) * 0.5:  # Only break if we're past halfway
                    end = start + break_point + 1

            chunk_text = text[start:end].strip()

            if chunk_text:
                # Create unique ID for chunk
                chunk_hash = hashlib.md5(
                    f"{metadata['source']}_{chunk_id}_{chunk_text[:100]}".encode()
                ).hexdigest()

                chunks.append({
                    'id': chunk_hash,
                    'text': chunk_text,
                    'metadata': {
                        **metadata,
                        'chunk_id': chunk_id,
                        'chunk_start': start,
                        'chunk_end': end
                    }
                })
                chunk_id += 1

            # Move start position with overlap
            start = end - self.chunk_overlap if end < text_length else text_length

        return chunks

    def create_embeddings(self, texts: List[str]) -> List[List[float]]:
        """Generate embeddings using OpenAI API."""
        try:
            response = self.openai_client.embeddings.create(
                model=settings.embedding_model,
                input=texts
            )
            return [item.embedding for item in response.data]
        except Exception as e:
            print(f"Error creating embeddings: {str(e)}")
            raise

    def process_documents(self, documents: List[Dict]) -> List[Dict]:
        """Process documents into chunks with embeddings."""
        all_chunks = []

        for doc in documents:
            if not doc.get('content'):
                continue

            # Create metadata
            metadata = {
                'source': doc['source'],
                'url': doc['url'],
                'scraped_at': doc['scraped_at']
            }

            # Chunk the document
            chunks = self.chunk_text(doc['content'], metadata)
            all_chunks.extend(chunks)

        print(f"Created {len(all_chunks)} chunks from {len(documents)} documents")

        # Generate embeddings in batches
        batch_size = 100
        for i in range(0, len(all_chunks), batch_size):
            batch = all_chunks[i:i + batch_size]
            texts = [chunk['text'] for chunk in batch]

            embeddings = self.create_embeddings(texts)

            for chunk, embedding in zip(batch, embeddings):
                chunk['embedding'] = embedding

            print(f"Generated embeddings for chunks {i} to {i + len(batch)}")

        return all_chunks


class VectorStore:
    """Manage Pinecone vector database operations."""

    def __init__(self):
        self.pc = Pinecone(api_key=settings.pinecone_api_key)
        self.index_name = settings.pinecone_index_name
        self.index = None

    def create_index(self):
        """Create Pinecone index if it doesn't exist."""
        existing_indexes = [index.name for index in self.pc.list_indexes()]

        if self.index_name not in existing_indexes:
            print(f"Creating index {self.index_name}...")
            self.pc.create_index(
                name=self.index_name,
                dimension=settings.embedding_dimension,
                metric='cosine',
                spec=ServerlessSpec(
                    cloud='aws',
                    region='us-east-1'
                )
            )
            print("Index created successfully")
        else:
            print(f"Index {self.index_name} already exists")

        self.index = self.pc.Index(self.index_name)

    def upsert_chunks(self, chunks: List[Dict], batch_size: int = 100):
        """Upload chunks to Pinecone."""
        if not self.index:
            self.create_index()

        vectors = []
        for chunk in chunks:
            vectors.append({
                'id': chunk['id'],
                'values': chunk['embedding'],
                'metadata': {
                    'text': chunk['text'][:1000],  # Pinecone metadata limit
                    'source': chunk['metadata']['source'],
                    'url': chunk['metadata']['url'],
                    'chunk_id': chunk['metadata']['chunk_id']
                }
            })

        # Upsert in batches
        for i in range(0, len(vectors), batch_size):
            batch = vectors[i:i + batch_size]
            self.index.upsert(vectors=batch)
            print(f"Uploaded {len(batch)} vectors to Pinecone")

        print(f"Total vectors uploaded: {len(vectors)}")

    def query(self, query_embedding: List[float], top_k: int = 5) -> List[Dict]:
        """Query the vector store."""
        if not self.index:
            self.index = self.pc.Index(self.index_name)

        results = self.index.query(
            vector=query_embedding,
            top_k=top_k,
            include_metadata=True
        )

        return [
            {
                'text': match['metadata']['text'],
                'source': match['metadata']['source'],
                'url': match['metadata']['url'],
                'score': match['score']
            }
            for match in results['matches']
        ]


if __name__ == "__main__":
    from scraper import EnergyWebScraper

    # Test the pipeline
    scraper = EnergyWebScraper()
    documents = scraper.scrape_all()

    processor = DocumentProcessor()
    chunks = processor.process_documents(documents)

    vector_store = VectorStore()
    vector_store.create_index()
    vector_store.upsert_chunks(chunks)

    print("\nPipeline completed successfully!")