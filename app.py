from flask import Flask, request, jsonify
import os
from openai import OpenAI

app = Flask(__name__)

client = OpenAI(
    base_url="https://router.huggingface.co/v1",
    api_key=os.environ["HF_TOKEN"]
)

memory = []

@app.route("/")
def home():
    return "🤖 My AI is online!"

@app.route("/chat", methods=["POST"])
def chat():
    global memory

    data = request.json
    message = data["message"]

    messages = [
        {
            "role": "system",
            "content": """You are my personal AI assistant.
You are friendly, smart, funny, and casual.
Remember things I tell you.
My name is Kaleb."""
        }
    ]

    messages.extend(memory[-20:])

    messages.append({
        "role": "user",
        "content": message
    })

    response = client.chat.completions.create(
        model="Qwen/Qwen2.5-7B-Instruct",
        messages=messages,
        max_tokens=300
    )

    answer = response.choices[0].message.content

    memory.append({
        "role": "user",
        "content": message
    })

    memory.append({
        "role": "assistant",
        "content": answer
    })

    return jsonify({"response": answer})

app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 10000)))
