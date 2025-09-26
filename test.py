from langchain_openai import ChatOpenAI
import os

llm = ChatOpenAI(
    model="openai/gpt-3.5-turbo",
    api_key=os.environ["OPENROUTER_API_KEY"],
    base_url="https://openrouter.ai/api/v1"
)

response = llm.invoke("Hello from OpenRouter!")
print(response.content)