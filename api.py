from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import List, Optional
from openai import OpenAI
from embeddings import DocumentProcessor, VectorStore
from config import settings
import uvicorn


app = FastAPI(title="Energy Trading RAG API", version="1.0.0")

# Initialize components
processor = DocumentProcessor()
vector_store = VectorStore()
openai_client = OpenAI(api_key=settings.openai_api_key)


class QueryRequest(BaseModel):
    query: str
    top_k: Optional[int] = 5
    max_tokens: Optional[int] = 500


class QueryResponse(BaseModel):
    query: str
    answer: str
    sources: List[dict]
    context_used: int


@app.get("/")
async def root():
    """Root endpoint with API information."""
    return {
        "name": "Energy Trading RAG API",
        "version": "1.0.0",
        "endpoints": {
            "/query": "POST - Query the energy trading knowledge base",
            "/health": "GET - Health check"
        }
    }


@app.get("/health")
async def health():
    """Health check endpoint."""
    return {"status": "healthy"}


@app.post("/query", response_model=QueryResponse)
async def query_endpoint(request: QueryRequest):
    """
    Query the energy trading knowledge base.

    Args:
        query: The question to ask
        top_k: Number of relevant documents to retrieve (default: 5)
        max_tokens: Maximum tokens in the response (default: 500)

    Returns:
        QueryResponse with answer and sources
    """
    try:
        # Generate query embedding
        query_embedding = processor.create_embeddings([request.query])[0]

        # Search vector store
        results = vector_store.query(query_embedding, top_k=request.top_k)

        if not results:
            raise HTTPException(
                status_code=404,
                detail="No relevant information found in the knowledge base"
            )

        # Build context from results
        context_parts = []
        for i, result in enumerate(results, 1):
            context_parts.append(
                f"[Source {i}: {result['source']}]\n{result['text']}\n"
            )

        context = "\n".join(context_parts)

        # Generate answer using OpenAI
        system_prompt = """You are an expert assistant for energy trading and electricity markets.
Answer questions based on the provided context. If the context doesn't contain enough information
to fully answer the question, say so and provide what information is available.
Be concise and cite your sources."""

        user_prompt = f"""Context:
{context}

Question: {request.query}

Please provide a clear, accurate answer based on the context above."""

        response = openai_client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ],
            max_tokens=request.max_tokens,
            temperature=0.7
        )

        answer = response.choices[0].message.content

        # Format sources for response
        sources = [
            {
                "source": result['source'],
                "url": result['url'],
                "relevance_score": round(result['score'], 3),
                "snippet": result['text'][:200] + "..."
            }
            for result in results
        ]

        return QueryResponse(
            query=request.query,
            answer=answer,
            sources=sources,
            context_used=len(results)
        )

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error processing query: {str(e)}")


@app.post("/index")
async def index_documents():
    """
    Trigger scraping and indexing of energy websites.
    This should be run periodically to update the knowledge base.
    """
    try:
        from scraper import EnergyWebScraper

        scraper = EnergyWebScraper()
        documents = scraper.scrape_all()

        chunks = processor.process_documents(documents)

        vector_store.create_index()
        vector_store.upsert_chunks(chunks)

        return {
            "status": "success",
            "documents_scraped": len(documents),
            "chunks_created": len(chunks),
            "message": "Knowledge base updated successfully"
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error indexing documents: {str(e)}")


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)