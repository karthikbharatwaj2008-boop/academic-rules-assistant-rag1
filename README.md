# Academic Rules Assistant (RAG Hackathon)

## Requirements
- Python 3.10 or newer
- The official `KLH_Document.pdf` regulations document
- A Gemini API key (Google AI Studio offers a free-tier key, subject to current limits)

## Run in VS Code
```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# macOS/Linux:
source .venv/bin/activate

pip install -r requirements.txt
streamlit run app.py
```

Open the local URL printed by Streamlit (usually http://localhost:8501).

## Use
1. Paste your Gemini API key in the sidebar.
2. Upload the official regulations PDF.
3. Click **Process / rebuild knowledge base**.
4. Ask a question in the chat box.
5. Expand **Retrieved evidence** to inspect the passages and PDF page numbers.

## Design note
- **Chunking:** Extract selectable text page-by-page. Split on paragraph boundaries into approximately 1,100-character chunks with 180-character overlap. Each chunk stores its source filename and PDF page number.
- **Embeddings/index:** `all-MiniLM-L6-v2` sentence-transformer embeddings; ChromaDB persistent local collection.
- **Retrieval:** Embed the user query and retrieve the five nearest chunks.
- **Generation:** Gemini receives only the retrieved passages and the question. The prompt forbids outside knowledge and requires an explicit unavailable response when evidence is insufficient.
- **Citations:** Retrieved passages carry their PDF page metadata; the evidence panel exposes the exact text and page for verification.

## Important limitations / next improvements
- This starter extracts selectable PDF text. If the regulations PDF is scanned, add OCR.
- Validate the 10 benchmark questions and tune chunk size / top-k against the actual PDF.
- For stronger citations, add section-heading detection and return only sources that support each individual claim.
- Do not claim a rule is absent solely because top-5 retrieval missed it; test retrieval recall and consider hybrid keyword + vector search.
