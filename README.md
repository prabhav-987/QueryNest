# QueryNest

Search multiple PDFs and check the original page behind an answer. QueryNest finds relevant passages with **MiniLM and FAISS**. Enable **Gemini** to generate a short answer with supporting quotes.

[![Open QueryNest](https://img.shields.io/badge/Open%20live%20demo-18584C?style=for-the-badge&logo=streamlit&logoColor=white)](https://querynest-ai.streamlit.app/) &nbsp; [How it works](#how-it-works) · [Run locally](#run-locally) · [Tests](#tests)

[![QueryNest home screen with a PDF uploader and sample library](docs/home.png)](https://querynest-ai.streamlit.app/)

## Try it without an API key

1. Open the [live demo](https://querynest-ai.streamlit.app/) and select **Open sample PDFs**.
2. Choose **What does the work-energy theorem state?** The first result should point to [Mechanics.pdf](examples/Mechanics.pdf), page 2.
3. Ask **Where does a capacitor store energy?** The top match should switch to [Circuits.pdf](examples/Circuits.pdf), page 1.

![Search results showing the work-energy theorem, its source PDF, page number and similarity score](docs/results.png)

## How it works

QueryNest uses retrieval-augmented generation (RAG). Indexing runs when you select **Index PDFs**. Each question then searches the same in-memory index.

```mermaid
flowchart TD
    A[PDF pages] --> B[Chunks with file and page metadata]
    B --> C[MiniLM embeddings]
    C --> D[FAISS index]
    Q[Question] --> E[MiniLM query vector]
    E --> F[Cosine similarity search]
    D --> F
    F --> G{Any matches at or above cutoff?}
    G -->|No| H[Insufficient evidence]
    G -->|Yes| I{Gemini enabled?}
    I -->|No| J[Show matching passages]
    I -->|Yes| K[Generate answer and quotes]
    K --> L{Source IDs and quotes valid?}
    L -->|Yes| M[Show answer with citations]
    L -->|No| H
```

| Stage | Implementation |
| --- | --- |
| Extract | pypdf reads each page separately. Each chunk retains its filename and physical PDF page number. |
| Split | Each chunk contains up to 800 characters. Neighbouring chunks on the same page share 120 characters to preserve context. |
| Embed | FastEmbed runs `all-MiniLM-L6-v2` on the app server and normalises each 384-dimensional vector. |
| Retrieve | FAISS `IndexFlatIP` ranks up to four passages by cosine similarity. The default cutoff is 0.30. |
| Verify | For Gemini answers, Python checks that each quoted passage appears in the referenced chunk. The app reads filenames and page numbers from the index. |

**What a citation proves.** The quote appears in the retrieved text. A model can still misinterpret a passage. Expand the source to check the claim. A similarity score measures how closely a passage matches the question, not the probability that the answer is correct.

## Run locally

Use Python 3.12 and Git. The first search downloads the embedding model.

```bash
git clone https://github.com/prabhav-987/QueryNest.git
cd QueryNest
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

On Windows, use `py -3.12 -m venv .venv` and activate with `.venv\Scripts\activate.bat` in Command Prompt.

**Optional Gemini answers.** Enable the sidebar toggle and enter a [Google AI Studio key](https://aistudio.google.com/apikey). For a local installation you can also set `GEMINI_API_KEY` and optionally `GEMINI_MODEL` in your environment. Keep credentials out of Git. API charges may apply.

## Tests

Run the checks from the project directory with your virtual environment active.

```bash
python check.py
```

The [test script](check.py) checks the expected source page for both sample questions and rejection of an unrelated cricket question. Simulated Gemini responses exercise valid quotes, invented quotes, invalid source IDs and malformed JSON. The checks require no API key and do not test a live Gemini request.

## Privacy and limits

- On the hosted demo, Streamlit processes uploaded PDFs on the server. Use the sample files for a public demonstration. Run the app on your own machine with Gemini off for private document search.
- Gemini mode sends the question, selected excerpts and up to two recent answered turns to Google.
- Use unlocked, text-based PDFs of up to 300 pages each. Image-only pages require OCR before upload.
- The index lives in the current session. Re-index after changing files. Re-indexing clears the conversation.
- A missing result can mean the cutoff excluded the right passage. Try the exact name or phrase from the PDF or lower the cutoff under **Search settings**.

## Code and attribution

[app.py](app.py) handles the Streamlit interface and session state. [rag.py](rag.py) handles extraction, vector search, Gemini requests and quote validation.

QueryNest adapts [Alejandro AO’s MultiPDF Chat App](https://github.com/alejandro-ao/ask-multiple-pdfs/tree/dc0155b3f909bc8a56b70d91d8ec550ace0fa921). This version replaces the tutorial’s LangChain pipeline with direct Python functions and adds page metadata, quote checks, a retrieval cutoff and a sample library.

[MIT licence](LICENSE)
