"""
NutritionRAG - answer generation: retrieve passages, have a language model write a short answer from them,
cite the sources, and say "not found" when the sources do not support an answer.

The answer-writing model is hosted online (default: Google Gemini, which has a free tier).
Retrieval (BM25 / dense / hybrid) still runs on your own computer.

Setup (once per terminal window, from the project folder with (venv) showing):
    export LLM_API_KEY=your-key-here        (paste the key after the = sign; never put it in a file)

Usage (after 'python src/retrieval.py build'):
    python src/rag.py "What HbA1c value defines prediabetes?"
    python src/rag.py demo                   # the 7 sample questions
    python src/rag.py                        # interactive: type questions, blank line to quit

Options:
    --method hybrid|bm25|dense     which retrieval method finds the passages (default hybrid)
    --k 8                          how many passages the model reads (default 8)
    --backend gemini|anthropic|openai|ollama     which model writes the answer (default gemini)
    --model NAME                   override the model (defaults: gemini-3.1-flash-lite, claude-haiku-5-5)
    --base-url URL                 for --backend openai (any OpenAI-compatible provider)
    --min-dense 0.0                optional retrieval gate (see below)
    --max-words 0                  keep only the first N words of each passage (0 = keep all)

Other backends (optional):
    anthropic   Claude via the Anthropic API (paid). Uses LLM_API_KEY.
    openai      Any OpenAI-compatible provider; needs --base-url and --model.
    ollama      A model running locally through the Ollama app (needs a computer with plenty of free RAM).

Guardrails:
  1. Prompt rule: answer ONLY from the numbered sources, otherwise reply NOT_FOUND.
  2. Optional retrieval gate (--min-dense): if the best dense similarity is below this value,
     skip the model and answer "not found". Off by default; evaluation showed the dense scores of answerable and out-of-corpus questions overlap.
"""
import argparse
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from retrieval import DEMO_QUESTIONS, Retriever, pages  # noqa: E402

GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"
BACKEND_DEFAULT_MODEL = {"gemini": "gemini-3.1-flash-lite", "anthropic": "claude-haiku-5-5"}
MAX_NEW_TOKENS = 350    # cap on answer length (all backends)

# Ollama-only settings (used only with --backend ollama)
OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://localhost:11434")
DEFAULT_MODEL = os.environ.get("OLLAMA_MODEL", "llama3.1:8b")
NUM_CTX = 4096          # Ollama's default window is small; 5 passages + prompt need about 3,000 tokens
KEEP_ALIVE = "30m"      # keep the local model in memory between questions
NOT_FOUND_TEXT = "Not found in the current knowledge base."

SYSTEM_PROMPT = """You are a nutrition and dietetics information assistant for students and dietitians.
Answer the question using ONLY the numbered sources provided. Rules:
1. Use only facts stated in the sources. Do not add facts from your own knowledge.
2. Write 2 to 6 short bullet points. Copy numbers, units and cutoffs exactly as written in the sources.
3. End every bullet with the number(s) of the supporting source(s), like [1] or [2][3].
4. If the sources do not contain enough information to answer the question, reply with exactly: NOT_FOUND
5. If the sources disagree or the evidence is limited (for example a small pilot trial), say so briefly."""


def build_prompt(question, hits, max_words=0):
    """max_words > 0 keeps only the first N words of each passage (faster, but may cut off the answer)."""
    blocks = []
    for n, h in enumerate(hits, start=1):
        c = h["chunk"]
        text = c["text"]
        if max_words and len(text.split()) > max_words:
            text = " ".join(text.split()[:max_words]) + " ..."
        blocks.append(f"[{n}] {c['label']} ({c['paper_type']}), {pages(c)}\n{text}")
    return ("SOURCES\n\n" + "\n\n".join(blocks) +
            f"\n\nQUESTION: {question}\n\nANSWER (bullets with citations, or NOT_FOUND):")


def ollama_chat(model, system, user, timeout=600):
    """Ollama backend: send one chat request to the Ollama app on this computer (temperature 0, fixed seed)."""
    body = json.dumps({
        "model": model, "stream": False, "keep_alive": KEEP_ALIVE,
        "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
        "options": {"temperature": 0, "seed": 0, "num_ctx": NUM_CTX, "num_predict": MAX_NEW_TOKENS},
    }).encode("utf-8")
    req = urllib.request.Request(f"{OLLAMA_URL}/api/chat", data=body,
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read().decode("utf-8"))["message"]["content"].strip()
    except urllib.error.HTTPError as e:
        if e.code == 404:
            raise SystemExit(f"Model '{model}' is not installed. Run: ollama pull {model}")
        raise SystemExit(f"Ollama error {e.code}: {e.read().decode('utf-8', 'replace')[:300]}")
    except urllib.error.URLError:
        raise SystemExit(f"Cannot reach Ollama at {OLLAMA_URL}. Open the Ollama app (or run 'ollama serve') and try again.")
    except TimeoutError:
        raise SystemExit("Ollama took too long to answer. Try a smaller model (for example llama3.2:3b).")


def _post_json(url, headers, payload, timeout=180, retries=5):
    """POST JSON and return the parsed reply. Retries when the provider is busy or says 'too many requests'."""
    body = json.dumps(payload).encode("utf-8")
    for attempt in range(retries + 1):
        req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json", **headers})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return json.loads(r.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            detail = e.read().decode("utf-8", "replace")[:300]
            if e.code in (429, 500, 502, 503, 504) and attempt < retries:
                try:
                    hinted = int(e.headers.get("Retry-After", "0") or 0)
                except ValueError:
                    hinted = 0
                wait = min(hinted or 10 * (attempt + 1), 60)
                why = "rate limit reached" if e.code == 429 else "the provider is busy"
                print(f"  ({why}, HTTP {e.code}; waiting {wait}s and retrying, attempt {attempt + 1} of {retries})")
                time.sleep(wait)
                continue
            if e.code in (401, 403):
                raise SystemExit(f"The provider rejected the API key (HTTP {e.code}). Check LLM_API_KEY. {detail}")
            if e.code == 404:
                raise SystemExit(f"Not found (HTTP 404): check --model and --base-url. {detail}")
            raise SystemExit(f"Provider error {e.code}: {detail}")
        except urllib.error.URLError as e:
            raise SystemExit(f"Cannot reach {url}: {e.reason}")
        except TimeoutError:
            raise SystemExit("The provider took too long to answer. Try again.")


def make_hosted_chat(backend, api_key, base_url=None):
    """Return a chat(model, system, user) function for a hosted provider (gemini, anthropic or openai-compatible)."""
    if not api_key:
        raise SystemExit("No API key found. In the terminal run:  export LLM_API_KEY=your-key-here")

    if backend == "anthropic":
        url = (base_url or "https://api.anthropic.com").rstrip("/") + "/v1/messages"

        def chat(model, system, user):
            data = _post_json(url, {"x-api-key": api_key, "anthropic-version": "2023-06-01"},
                              {"model": model, "max_tokens": MAX_NEW_TOKENS, "temperature": 0,
                               "system": system, "messages": [{"role": "user", "content": user}]})
            return "".join(b.get("text", "") for b in data.get("content", [])).strip()
        return chat

    if backend in ("openai", "gemini"):
        if backend == "gemini":
            base_url = base_url or GEMINI_BASE_URL
        if not base_url:
            raise SystemExit("Add --base-url, for example the provider's OpenAI-compatible URL from its docs.")
        url = base_url.rstrip("/") + "/chat/completions"

        def chat(model, system, user):
            data = _post_json(url, {"Authorization": f"Bearer {api_key}"},
                              {"model": model, "temperature": 0, "max_tokens": MAX_NEW_TOKENS,
                               "messages": [{"role": "system", "content": system},
                                            {"role": "user", "content": user}]})
            return (data["choices"][0]["message"]["content"] or "").strip()
        return chat

    raise SystemExit(f"Unknown backend: {backend}")


def answer_question(question, retriever, method="hybrid", k=8, model=DEFAULT_MODEL,
                    min_dense=0.0, chat=None, max_words=0):
    """Return a dict with the answer, the retrieved hits and which source numbers were cited.
    Called by the web app (src/app.py) and the evaluation scripts.
    `chat` is the answer-writing function, e.g. make_hosted_chat("gemini", key)."""
    if chat is None:
        raise ValueError("Pass chat=make_hosted_chat(...) (or ollama_chat) to answer_question.")
    if method != "bm25" and not retriever.has_dense:
        method = "bm25"
    t0 = time.perf_counter()
    hits = retriever.search(question, method, k)
    res = {"question": question, "method": method, "model": model, "hits": hits,
           "answer": "", "not_found": False, "gate": None, "cited": [], "warning": None,
           "t_retrieve": time.perf_counter() - t0, "t_generate": 0.0}

    dense_scores = [h["dense"] for h in hits if h["dense"] is not None]
    if min_dense and dense_scores and max(dense_scores) < min_dense:
        res.update(not_found=True, gate="retrieval", answer=NOT_FOUND_TEXT)
        return res

    t1 = time.perf_counter()
    raw = chat(model, SYSTEM_PROMPT, build_prompt(question, hits, max_words))
    res["t_generate"] = time.perf_counter() - t1
    if "NOT_FOUND" in raw:
        res.update(not_found=True, gate="model", answer=NOT_FOUND_TEXT)
        return res
    cited = sorted({int(n) for n in re.findall(r"\[(\d+)\]", raw) if 1 <= int(n) <= len(hits)})
    res.update(answer=raw, cited=cited)
    if not cited:
        res["warning"] = "The answer has no source citations; treat it with caution."
    return res


def show_result(res):
    hits = res["hits"]
    print("\n" + "=" * 90)
    print("QUESTION:", res["question"])
    print(f"(retrieval: {res['method']} | model: {res['model']} | "
          f"search {res['t_retrieve']:.1f}s, model {res['t_generate']:.0f}s)\n")
    if res["not_found"]:
        why = "retrieval too weak" if res["gate"] == "retrieval" else "the retrieved passages do not answer it"
        print(f"{NOT_FOUND_TEXT} ({why})")
        print("\nClosest passages retrieved (not enough to answer):")
        shown = range(1, min(3, len(hits)) + 1)
    else:
        print(res["answer"])
        if res["warning"]:
            print("\n! " + res["warning"])
        print("\nSOURCES USED:")
        shown = res["cited"]
    seen = set()
    for n in shown:
        c = hits[n - 1]["chunk"]
        print(f"  [{n}] {c['label']} ({c['paper_type']}), {pages(c)}")
        if c["citation"] and not res["not_found"] and c["paper_id"] not in seen:
            seen.add(c["paper_id"])
            print(f"      {c['citation']}")
    others = [n for n in range(1, len(hits) + 1) if n not in set(shown)]
    if others and not res["not_found"]:
        print("Other passages retrieved: " + ", ".join(
            f"[{n}] {hits[n-1]['chunk']['label']} {pages(hits[n-1]['chunk'])}" for n in others))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("question", nargs="?", help="a question, or 'demo'; leave empty for interactive mode")
    ap.add_argument("--backend", default=os.environ.get("LLM_BACKEND", "gemini"),
                    choices=["gemini", "anthropic", "openai", "ollama"], help="which model writes the answer")
    ap.add_argument("--model", default=None, help="model name (default depends on the backend)")
    ap.add_argument("--base-url", default=os.environ.get("LLM_BASE_URL"), help="for --backend openai (or to override gemini)")
    ap.add_argument("--method", default="hybrid", choices=["bm25", "dense", "hybrid"])
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--min-dense", type=float, default=0.0)
    ap.add_argument("--max-words", type=int, default=0,
                    help="keep only the first N words of each passage (speeds things up; 0 = keep all)")
    args = ap.parse_args()

    if args.backend == "ollama":
        model = args.model or DEFAULT_MODEL
        chat = ollama_chat
    else:
        model = args.model or os.environ.get("LLM_MODEL") or BACKEND_DEFAULT_MODEL.get(args.backend)
        if not model:
            raise SystemExit("Add --model <model-name> (or: export LLM_MODEL=<model-name>) for this backend.")
        key = os.environ.get("LLM_API_KEY") or os.environ.get("GEMINI_API_KEY") or os.environ.get("ANTHROPIC_API_KEY")
        chat = make_hosted_chat(args.backend, key, args.base_url)

    r = Retriever()
    if args.method != "bm25" and not r.has_dense:
        print("No dense index yet (run 'python src/retrieval.py build'); using bm25.")
        args.method = "bm25"

    def ask(q):
        show_result(answer_question(q, r, args.method, args.k, model, args.min_dense,
                                    chat=chat, max_words=args.max_words))

    if args.question == "demo":
        for q in DEMO_QUESTIONS:
            ask(q)
    elif args.question:
        ask(args.question)
    else:
        while True:
            q = input("\nQuestion (blank line to quit): ").strip()
            if not q:
                break
            ask(q)


if __name__ == "__main__":
    main()
