"""LLM backends. LLM_BACKEND=ollama (default, small local run) or nim (NVIDIA NIM, OpenAI-compatible).
The NIM key is read only from os.environ['NVIDIA_API_KEY'] and is never logged or stored."""
import requests, json, time, os, re, threading, random
BACKEND = os.environ.get("LLM_BACKEND", "ollama")
OLLAMA = "http://127.0.0.1:11435/api/generate"
NIM = "https://integrate.api.nvidia.com/v1/chat/completions"
if BACKEND == "nim":
    GEN_MODEL = os.environ.get("GEN_MODEL", "nvidia/nemotron-3-ultra-550b-a55b")
    JUDGE_MODEL = os.environ.get("JUDGE_MODEL", "mistralai/mistral-large-4-1t-a52b")
else:
    GEN_MODEL = "qwen2.5:1.5b"; JUDGE_MODEL = "llama3.2:1b"
RPM = int(os.environ.get("NIM_RPM", "35"))  # free tier ~40 req/min; stay below
_lock = threading.Lock(); _stamps = []
def _rate_limit():
    while True:
        with _lock:
            now = time.time()
            while _stamps and now - _stamps[0] > 60: _stamps.pop(0)
            if len(_stamps) < RPM: _stamps.append(now); return
            wait = 60 - (now - _stamps[0]) + 0.1
        time.sleep(wait)
def _extract_json(s):
    m = re.search(r"\{.*\}", s, re.S); return m.group(0) if m else s
def _nim(prompt, model, max_tokens, json_mode, temperature=0, seed=42):
    msgs = [{"role": "user", "content": prompt + ("\nAntworte ausschließlich mit einem JSON-Objekt." if json_mode else "")}]
    body = {"model": model, "messages": msgs, "temperature": temperature, "seed": seed, "max_tokens": max(max_tokens, int(os.environ.get("NIM_MIN_TOKENS", "2048")))}  # reasoning models spend tokens on reasoning_content
    for attempt in range(7):
        _rate_limit()
        try:
            r = requests.post(NIM, headers={"Authorization": "Bearer " + os.environ["NVIDIA_API_KEY"]}, json=body, timeout=300)
            if r.status_code in (429, 500, 502, 503, 504): raise requests.HTTPError(f"status {r.status_code}")  # message only; headers never logged
            r.raise_for_status()
            c = (r.json()["choices"][0]["message"].get("content") or "")
            c = re.sub(r"<think>.*?</think>", "", c, flags=re.S).strip()  # ignore reasoning
            return _extract_json(c) if json_mode else c
        except (requests.RequestException, KeyError, ValueError) as e:
            if attempt == 6: raise RuntimeError(f"NIM call failed: {type(e).__name__}: {str(e)[:80]}") from None
            time.sleep(min(120, 4 * 2 ** attempt) + random.random())
def generate(prompt, model=None, max_tokens=256, json_mode=False, num_ctx=4096):
    model = model or GEN_MODEL
    if BACKEND == "nim": return _nim(prompt, model, max_tokens, json_mode)
    body = {"model": model, "prompt": prompt, "stream": False, "options": {"temperature": 0, "seed": 42, "num_predict": max_tokens, "num_ctx": num_ctx, "num_gpu": 0, "num_thread": 4}}
    if json_mode: body["format"] = "json"
    for attempt in range(4):  # retry transient Ollama 500s
        try:
            r = requests.post(OLLAMA, json=body, timeout=600); r.raise_for_status(); return r.json()["response"].strip()
        except requests.RequestException:
            if attempt == 3: raise
            time.sleep(10 * (attempt + 1))
