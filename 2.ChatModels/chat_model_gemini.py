from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv
import os

load_dotenv()

llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",  # free tier friendly
    google_api_key=os.getenv("GEMINI_API_KEY"),
   
)

result = llm.invoke("write a poem about india?")
print(result.content)