from langchain_anthropic import ChatAnthropic
from dotenv import load_dotenv
import os

load_dotenv()

llm = ChatAnthropic(
    model="claude-3-haiku-20240307",  # or claude-3-sonnet / claude-3-opus
    anthropic_api_key=os.getenv("Claude_API_KEY"),
    temperature=0.3,
    max_tokens=50
)

result = llm.invoke("write a poem about india?")
print(result.content)