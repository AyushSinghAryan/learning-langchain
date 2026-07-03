import os

from langchain_openai import ChatOpenAI
from dotenv import load_dotenv

load_dotenv()

llm = ChatOpenAI(
	model="llama-3.1-8b-instant",
	base_url="https://api.groq.com/openai/v1",
	api_key=os.getenv("GROQ_API_KEY"),
)


# llm = OpenAI(model="gpt-3.5-turbo", api_key=os.getenv("OPENAI_API_KEY"))
result = llm.invoke("What is the capital of India?")
print(result.content)
# under the using chat based model
# this is a chat based model not actual llm model they are paid 