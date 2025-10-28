import requests
from bs4 import BeautifulSoup
from typing import List, Dict
import time
from datetime import datetime


class EnergyWebScraper:
    """Scraper for energy trading and electricity price websites."""

    def __init__(self):
        self.headers = {
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'
        }
        self.sources = [
            {
                'name': 'EirGrid SmartGrid Dashboard',
                'url': 'https://www.eirgridgroup.com/how-the-grid-works/system-information/',
                'type': 'ireland_electricity'
            },
            {
                'name': 'Energy Ireland News',
                'url': 'https://energyireland.ie/news/',
                'type': 'energy_news'
            }
        ]

    def scrape_url(self, url: str, source_name: str) -> Dict[str, str]:
        """Scrape a single URL and return structured content."""
        try:
            response = requests.get(url, headers=self.headers, timeout=10)
            response.raise_for_status()

            soup = BeautifulSoup(response.content, 'html.parser')

            # Remove script and style elements
            for script in soup(['script', 'style', 'nav', 'footer', 'header']):
                script.decompose()

            # Extract text content
            text = soup.get_text(separator=' ', strip=True)

            # Clean up whitespace
            lines = (line.strip() for line in text.splitlines())
            text = ' '.join(line for line in lines if line)

            return {
                'source': source_name,
                'url': url,
                'content': text,
                'scraped_at': datetime.now().isoformat(),
                'length': len(text)
            }

        except Exception as e:
            print(f"Error scraping {url}: {str(e)}")
            return {
                'source': source_name,
                'url': url,
                'content': '',
                'error': str(e),
                'scraped_at': datetime.now().isoformat()
            }

    def scrape_all(self) -> List[Dict[str, str]]:
        """Scrape all configured sources."""
        documents = []

        for source in self.sources:
            print(f"Scraping {source['name']}...")
            doc = self.scrape_url(source['url'], source['name'])
            if doc['content']:
                documents.append(doc)
                print(f"✓ Scraped {len(doc['content'])} characters from {source['name']}")
            else:
                print(f"✗ Failed to scrape {source['name']}")

            # Be polite to servers
            time.sleep(2)

        return documents

    def add_source(self, name: str, url: str, source_type: str = 'general'):
        """Add a new source to scrape."""
        self.sources.append({
            'name': name,
            'url': url,
            'type': source_type
        })


if __name__ == "__main__":
    scraper = EnergyWebScraper()
    docs = scraper.scrape_all()

    print(f"\nScraped {len(docs)} documents")
    for doc in docs:
        print(f"- {doc['source']}: {doc['length']} characters")