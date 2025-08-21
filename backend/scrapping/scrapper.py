import requests
from bs4 import BeautifulSoup
import os
from time import sleep

DOC_URLS = [
    "https://docs.locationiq.com/docs/search-forward-geocoding",
    "https://docs.locationiq.com/docs/reverse-geocoding",
    "https://docs.locationiq.com/docs/autocomplete",
    "https://docs.locationiq.com/docs/nearby-poi",
    "https://docs.locationiq.com/reference/search",
    "https://docs.locationiq.com/reference/search-structured",
    "https://docs.locationiq.com/reference/search-postalcode",
    "https://docs.locationiq.com/reference/reverse-api",
    "https://docs.locationiq.com/reference/autocomplete-2",
    "https://docs.locationiq.com/reference/lookup-1",
    "https://docs.locationiq.com/reference/nearest"
]
for doc_url in DOC_URLS:
    response = requests.get(doc_url)
    sleep(1)
    soup = BeautifulSoup(response.text, "html.parser")

    # 2. Extract text from docs
    # We'll keep paragraphs, headers, and code samples
    content_blocks = []
    for element in soup.find_all(["p", "h1", "h2", "h3", "h4", "h5", "h6", "code", "li", "pre", "ul", "ol"]):
      text = element.get_text(strip=True)
      if text:
        content_blocks.append(text)

    # 3. Combine content into a single string
    doc_text = "\n".join(content_blocks)

    # 4. Save to a file
    filename = os.path.join(os.path.dirname(__file__), 'docs', f'docs{doc_url.split("/")[-1]}.txt')
    os.makedirs(os.path.dirname(filename), exist_ok=True)
    with open(filename, "w", encoding="utf-8") as f:
      f.write(doc_text)
