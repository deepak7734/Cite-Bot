import os
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

client = OpenAI(
    base_url="https://openrouter.ai/api/v1",
    api_key=os.getenv("OPENROUTER_API_KEY"),
)

def answer_query_with_llm(
    query: str,
    context_chunks: list,
    model_name: str = "meta-llama/llama-3.3-70b-instruct",
) -> str:
    context = "\n".join(context_chunks)
    prompt = (
        "You are an assistant. Answer the question based ONLY on the provided context below. "
        "If the context does not contain the answer, reply with: "
        "'I cannot find the answer in the provided document.' Do not make up an answer.\n\n"
        f"Context:\n{context}\n\n"
        f"Question: {query}\n"
        "Answer:"
    )

    response = client.chat.completions.create(
        messages=[{"role": "user", "content": prompt}],
        model=model_name,
    )

    return response.choices[0].message.content
