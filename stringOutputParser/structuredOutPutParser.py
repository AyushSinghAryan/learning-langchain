import os

from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import PydanticOutputParser
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field

load_dotenv()

model = ChatOpenAI(
    model="llama-3.1-8b-instant",
    base_url=os.getenv("GROQ_API_URL", "https://api.groq.com/openai/v1"),
    api_key=os.getenv("GROQ_API_KEY"),
    temperature=0,
)

class Facts(BaseModel):
    fact_1: str = Field(description='Fact 1 about the topic')
    fact_2: str = Field(description='Fact 2 about the topic')
    fact_3: str = Field(description='Fact 3 about the topic')


parser = PydanticOutputParser(pydantic_object=Facts)

template = PromptTemplate(
    template='Give 3 facts about {topic}\n{format_instruction}',
    input_variables=['topic'],
    partial_variables={'format_instruction': parser.get_format_instructions()}
)

chain = template | model | parser

result = chain.invoke({'topic':'black hole'})

print(result)