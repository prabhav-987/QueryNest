"""Run python check.py from this folder. No Gemini key required."""
import json
from pathlib import Path
from fastembed import TextEmbedding
from rag import Library, NO_ANSWER, answer, read_pages

pages = []
for path in sorted(Path("examples").glob("*.pdf")):
    chunks, skipped = read_pages(path.name, path.read_bytes())
    assert not skipped
    pages.extend(chunks)
assert len(pages) == 4
library = Library(pages, TextEmbedding(model_name="sentence-transformers/all-MiniLM-L6-v2"))
question = "What does the work-energy theorem state?"
for q, target in [(question, ("Mechanics.pdf", 2)),
                  ("Where does a capacitor store energy?", ("Circuits.pdf", 1)),
                  ("Who won the IPL cricket final?", None)]:
    first, score = library.search(q, -1)[0]
    print(q, round(score, 3), first.file, first.page)
    hits = library.search(q, 0.30)
    if target:
        assert hits and (first.file, first.page) == target
    else:
        assert not hits
        assert answer(q, hits, [], None) == (NO_ANSWER, [])

hits = library.search(question, 0.30)
def simulate(i, quote):
    return lambda data: json.dumps({"answer":"Example answer", "evidence":[{"id":i, "quote":quote}]})

quote = "net work equals the change in kinetic energy"
assert answer(question, hits, [], simulate(1, quote))[1][0][0].page == 2
assert answer(question, hits, [], simulate(1, "invented text"))[0] == NO_ANSWER
assert answer(question, hits, [], simulate(99, quote))[0] == NO_ANSWER
assert answer(question, hits, [], lambda data: "invalid")[0] == NO_ANSWER
print("Passed retrieval and simulated citation checks.")
