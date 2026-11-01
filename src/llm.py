import requests, json, time
OLLAMA="http://127.0.0.1:11435/api/generate"
GEN_MODEL="qwen2.5:1.5b"; JUDGE_MODEL="llama3.2:1b"
def generate(prompt, model=GEN_MODEL, max_tokens=256, json_mode=False, num_ctx=4096):
    body={"model":model,"prompt":prompt,"stream":False,"options":{"temperature":0,"seed":42,"num_predict":max_tokens,"num_ctx":num_ctx,"num_gpu":0,"num_thread":4}}
    if json_mode: body["format"]="json"
    for attempt in range(4):  # retry transient Ollama 500s (seen once under box contention)
        try:
            r=requests.post(OLLAMA,json=body,timeout=600); r.raise_for_status(); return r.json()["response"].strip()
        except requests.RequestException:
            if attempt==3: raise
            time.sleep(10*(attempt+1))
