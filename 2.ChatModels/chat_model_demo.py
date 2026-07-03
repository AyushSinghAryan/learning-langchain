from langchain_openai import ChatOpenAI
from dotenv import load_dotenv
import os
load_dotenv()

llm = ChatOpenAI(
	model="llama-3.1-8b-instant",
	base_url="https://api.groq.com/openai/v1",
	api_key=os.getenv("GROQ_API_KEY"),
    temperature=0.3,
    max_completion_tokens=5

)

result = llm.invoke("write a poem about india?")
print(result.content)
