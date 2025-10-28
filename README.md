# Energy Trading RAG Pipeline

A Retrieval-Augmented Generation (RAG) system for answering questions about energy trading and electricity prices, with a focus on the Irish energy market.

## Features

- Web scraping of energy trading websites (EirGrid, Energy Ireland News)
- OpenAI embeddings for semantic search
- Pinecone vector database for efficient retrieval
- FastAPI REST API with `/query` endpoint
- Python CLI for easy interaction
- Automatic document chunking and indexing

## Architecture

```
┌─────────────┐
│   Scraper   │ ──> Scrapes energy websites
└──────┬──────┘
       │
       v
┌─────────────┐
│  Processor  │ ──> Chunks text & creates embeddings
└──────┬──────┘
       │
       v
┌─────────────┐
│  Pinecone   │ ──> Stores vector embeddings
└──────┬──────┘
       │
       v
┌─────────────┐
│     API     │ ──> Query endpoint
│     CLI     │ ──> Command-line interface
└─────────────┘
```

## Prerequisites

- Python 3.8+
- OpenAI API key
- Pinecone API key

## Setup

### 1. Clone or Download

```bash
cd /Users/mownieshasokan/PythonProject/testing
```

### 2. Create Virtual Environment

```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure Environment

Copy `.env.example` to `.env` and fill in your API keys:

```bash
cp .env.example .env
```

Edit `.env`:

```
OPENAI_API_KEY=sk-your-openai-key-here
PINECONE_API_KEY=your-pinecone-key-here
PINECONE_ENVIRONMENT=your-pinecone-environment
PINECONE_INDEX_NAME=energy-trading-qa
```

### 5. Get API Keys

**OpenAI:**
- Visit https://platform.openai.com/api-keys
- Create a new API key

**Pinecone:**
- Visit https://app.pinecone.io/
- Sign up for free tier
- Create a new API key
- Note your environment (e.g., `us-east-1-aws`)

## Usage

### Command-Line Interface

#### 1. Index Documents (First Time Setup)

```bash
python cli.py index
```

This will:
- Scrape configured energy websites
- Process and chunk the content
- Generate embeddings
- Upload to Pinecone

#### 2. Query the System

```bash
python cli.py query "What are current Ireland electricity prices?"
```

Example queries:
- "What are current Ireland electricity prices?"
- "How does the Irish electricity grid work?"
- "What is EirGrid's role in energy trading?"
- "What are the latest energy news in Ireland?"

#### 3. Interactive Mode

```bash
python cli.py interactive
```

This starts an interactive session where you can ask multiple questions.

### REST API

#### 1. Start the API Server

```bash
# Option 1: Using the script
chmod +x start_api.sh
./start_api.sh

# Option 2: Direct command
python api.py
```

The API will be available at `http://localhost:8000`

#### 2. API Endpoints

**Health Check:**
```bash
curl http://localhost:8000/health
```

**Query:**
```bash
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{
    "query": "What are current Ireland electricity prices?",
    "top_k": 5,
    "max_tokens": 500
  }'
```

**Index Documents:**
```bash
curl -X POST http://localhost:8000/index
```

**API Documentation:**
Visit `http://localhost:8000/docs` for interactive Swagger documentation.

### Python Code Usage

```python
from embeddings import DocumentProcessor, VectorStore
from openai import OpenAI
from config import settings

# Initialize components
processor = DocumentProcessor()
vector_store = VectorStore()
openai_client = OpenAI(api_key=settings.openai_api_key)

# Query
query = "What are current Ireland electricity prices?"
query_embedding = processor.create_embeddings([query])[0]
results = vector_store.query(query_embedding, top_k=5)

# Generate answer
context = "\n".join([r['text'] for r in results])
response = openai_client.chat.completions.create(
    model="gpt-4o-mini",
    messages=[
        {"role": "system", "content": "You are an energy trading expert."},
        {"role": "user", "content": f"Context: {context}\n\nQuestion: {query}"}
    ]
)

print(response.choices[0].message.content)
```

## Project Structure

```
.
├── api.py              # FastAPI REST API
├── cli.py              # Command-line interface
├── scraper.py          # Web scraping logic
├── embeddings.py       # Document processing & vector store
├── config.py           # Configuration management
├── requirements.txt    # Python dependencies
├── .env.example        # Environment template
├── .env                # Your credentials (git-ignored)
├── .gitignore          # Git ignore rules
├── start_api.sh        # Helper script to start API
└── README.md           # This file
```

## Configuration

Edit `config.py` to customize:

- `embedding_model`: OpenAI embedding model (default: `text-embedding-3-small`)
- `chunk_size`: Text chunk size (default: 1000 characters)
- `chunk_overlap`: Overlap between chunks (default: 200 characters)
- `embedding_dimension`: Embedding dimension (default: 1536)

## Adding More Data Sources

Edit `scraper.py` to add more websites:

```python
scraper = EnergyWebScraper()
scraper.add_source(
    name="My Energy Source",
    url="https://example.com/energy-news",
    source_type="energy_news"
)
```

## Troubleshooting

### "No module named 'config'"

Make sure you're in the project directory and have activated the virtual environment.

### "No relevant information found"

Run `python cli.py index` first to populate the database.

### Pinecone errors

- Check your API key and environment in `.env`
- Ensure you're using a valid Pinecone region
- Free tier has limitations on index size

### OpenAI rate limits

- The free tier has rate limits
- Consider adding retry logic for production use
- Use smaller `top_k` values to reduce token usage

## Performance Tips

1. **Batch Processing**: Index documents during off-peak hours
2. **Caching**: The system doesn't cache by default; consider adding Redis
3. **Rate Limiting**: Add rate limiting for production deployments
4. **Embeddings**: Use `text-embedding-3-small` for cost efficiency

## Cost Estimation

Approximate costs for 100 queries:

- OpenAI Embeddings: ~$0.002
- OpenAI GPT-4o-mini: ~$0.05
- Pinecone (free tier): $0

Total: ~$0.052 per 100 queries

## Future Enhancements

- [ ] Add more energy data sources
- [ ] Implement caching layer
- [ ] Add user authentication
- [ ] Real-time price monitoring
- [ ] Historical data analysis
- [ ] Export answers to PDF/CSV
- [ ] Web UI interface
- [ ] Scheduled automatic re-indexing

## License

MIT

## Support

For issues or questions, please open an issue on the project repository.