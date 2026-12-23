import requests, time

start = time.time()
r = requests.post("http://localhost:11434/api/chat", json={
    "model": "qwen3.5:9b",
    "messages": [{"role": "user", "content": "Enflasyon nedir? İki cümleyle anlat."}],
    "think": False,
    "stream": False,
})
data = r.json()
print(data["message"]["content"])
print(f"\nSüre: {time.time() - start:.1f} sn, üretilen token: {data['eval_count']}")
