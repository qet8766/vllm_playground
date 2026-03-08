import httpx
from openai import OpenAI

client = OpenAI(base_url="http://localhost:5711/v1", api_key="dummy")

# Auto-detect the served model
models = httpx.get("http://localhost:5711/v1/models").json()
model = models["data"][0]["id"]
print(f"Using model: {model}\n")

response = client.chat.completions.create(
    model=model,
    messages=[{"role": "user", "content": "Hello! What model are you?"}],
    max_tokens=256,
)
print(response.choices[0].message.content)
