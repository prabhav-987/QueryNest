# QueryNest · Ask questions across PDFs

An educational rewrite of [Alejandro AO's MultiPDF Chat App](https://github.com/alejandro-ao/ask-multiple-pdfs/tree/dc0155b3f909bc8a56b70d91d8ec550ace0fa921), MIT. Keep the attribution and LICENSE when sharing. This version uses direct Python functions in place of the original LangChain chain, local MiniLM embeddings, FAISS, pypdf, Streamlit and the Google Gen AI SDK. It does not require an OpenAI account.

## 1. First run

Extract the ZIP. Use a 64-bit Python 3.12 installation. Open a terminal inside the folder containing app.py. On Windows you can type cmd in File Explorer's address bar and press Enter.

Windows Command Prompt
```bat
py -3.12 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe check.py
.venv\Scripts\python.exe -m streamlit run app.py
```

macOS or Linux
```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python check.py
.venv/bin/python -m streamlit run app.py
```

A virtual environment keeps project libraries separate. The first check downloads the English MiniLM model. Allow internet access and time for the download. No Gemini key is needed for check.py. Open the Local URL printed in the terminal. Stop with Ctrl+C. Later, only repeat the last command. If the Python launcher is missing, install Python 3.12 and reopen the terminal. If pip cannot find a wheel, check your Python version, CPU architecture and package index.

## 2. First demo

1. Upload both files in examples and click **Index PDFs**. Expect four chunks. Leave Gemini off to inspect search results.
2. Ask “What does the work-energy theorem state?” Expand the top result. It should show Mechanics.pdf page 2.
3. Ask “Where does a capacitor store energy?” Expect Circuits.pdf page 1.
4. Ask “Who won the IPL cricket final?” Expect insufficient evidence at the default threshold.
5. To generate prose, create your own key at [Google AI Studio](https://aistudio.google.com/apikey). Check your available models, quotas and pricing. Turn on Gemini, paste the key in the password field and repeat question 2. If the default model isn't available, enter a text model ID from your account that supports generateContent and JSON output. Expect a short answer and an expandable quote matching the PDF. This is the live integration check. check.py uses simulated model output.
6. Never post the key in a chat, screenshot, source file or GitHub commit. The app also accepts GEMINI_API_KEY and GEMINI_MODEL as environment variables. A .env file alone is not loaded.

Use small, non-sensitive, text-based PDFs. With Gemini enabled the selected text, question and up to two recent answered turns go to Google. Local search runs on the machine hosting Streamlit. The model cache is shared, but each session keeps its own index and conversation in memory. Re-indexing resets history. Removing a file from the picker does not remove its indexed data until you re-index or forget the index. Close the session after use. This is a local learning app without public hosting controls.

## 3. Understand the program from scratch

RAG means retrieval-augmented generation. Imagine answering an open-book exam. Retrieval selects passages. Generation writes an answer based on them. There is no fine-tuning. Adding a PDF changes the searchable index.

Read rag.py first. A function takes input and returns a result. A list stores items in order. A dictionary maps names to values. A class bundles data and functions. In a method, self is the current object. A dataclass gives named fields to a record.

### Indexing happens once per click

1. **read_pages** receives one filename and its bytes. BytesIO makes these act like a file. PdfReader reads the pages. enumerate starts at 1 so the displayed number matches the PDF viewer's physical page position. The printed page label may differ. split and join collapse whitespace. Image-only pages are skipped because there is no OCR.
2. **Chunk** stores file, page and text together. The old app joined all pages and lost these links. Here a 1,300-character page produces slices [0,800) and [680,1300). The repeated 120 characters protect sentences near a cut. More overlap also increases storage and repetition. A sentence crossing pages can still be split.
3. **unit_vectors** runs a local model from Hugging Face using FastEmbed. It converts each passage into 384 numbers that represent meaning. A NumPy array stores one row per passage. FAISS scales each row to length one. Long passages can still exceed the model's token limit because characters and tokens differ.
4. **Library** holds the original pieces, model and index. IndexFlatIP stores vectors in insertion order. FAISS row 0 refers to pieces[0]. Search compares every vector. With N chunks and d dimensions, search takes O(Nd) time and vectors occupy O(Nd) memory. This suits small collections.

### Asking a question

5. **search** embeds the query with the same model. For two unit vectors the dot product equals cosine similarity. For example, [1,0] dotted with [0.8,0.6] gives 0.8. A score is not a probability. FAISS returns the highest four scores and their integer row IDs. zip pairs scores with IDs. The list comprehension keeps only rows above or equal to the slider threshold.
6. **answer** immediately returns an insufficient-evidence message if the list is empty. This avoids a Gemini call. Otherwise it assigns temporary IDs starting at 1 to the selected passages. ID 1 means the best match for this question, not page 1. Only the selected text and recent context enter the prompt.
7. **ask_gemini** sends JSON through the Google SDK. RULES asks for an answer and exact supporting quotes or an empty result. The API key authenticates the request. In app.py the lambda passes the credentials to this function. In check.py a fake function stands in for the API so tests are repeatable.
8. **Validation** parses JSON, checks every reference ID, checks each quote against the corresponding text, then takes file and page from the original Chunk. A missing quote, invented passage ID or invalid JSON triggers the fallback. A real quote can still be irrelevant or misinterpreted. Read it before trusting an answer. An insufficient-evidence message can mean validation failed, even when retrieval worked.

### The interface

9. **app.py** reruns when you interact with a widget. session_state keeps the index and chat between reruns. cache_resource avoids reloading MiniLM per click. The file picker collects uploads. Clicking Index PDFs builds the Library. The app shows results as plain text with expandable sources.
10. For pronouns like “it” the search includes the previous question. This heuristic can bring in the wrong topic. Use a standalone question or clear the conversation. With Gemini off you see raw passages. With Gemini on you see validated quotes. A failed API call is reported separately from a retrieval miss.

## 4. Make it your own in two days

Day one: run check.py and the demo, then trace one question through each function. Change the slider to 0.90 and observe a missed answer. Put it back to 0.30. Inspect the source passages before enabling generation.

Day two: use your own notes. Write 10 answerable and 5 unrelated questions before testing. Record the correct page for each answerable question. Compare thresholds 0.20, 0.30 and 0.45. For each, count how often the expected page appears in the top four and how often unrelated questions return no results. Higher cutoffs can reject valid paraphrases. A topic match alone cannot prove an answer exists. Try asking for the price of the capacitor in the example. Local search may find the capacitor page while Gemini should decline. Record failures honestly.

Add one change yourself, such as a switch for top-k results. Replace the hard-coded default at the search call in app.py with a slider value and repeat the experiment. In interviews explain the original tutorial, your own changes and measured results separately. Never report the included three demo questions as general accuracy.
