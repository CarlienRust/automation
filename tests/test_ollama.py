import requests

url = "http://localhost:11434/v1/chat/completions"
payload = {
    "model": "mistral",
    "messages": [{"role": "user", "content": "Hello"}],
    "max_tokens": 20,
    "temperature": 0.7
}

try:
    resp = requests.post(url, json=payload, timeout=10)
    print(resp.status_code)
    print(resp.json())
except Exception as e:
    print(f"Error: {e}")
