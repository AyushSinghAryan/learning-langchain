import os
import json
import re
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import PydanticOutputParser
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field

load_dotenv()

# Use GROQ / Groq-provided model instead of Hugging Face
model = ChatOpenAI(
    model="llama-3.1-8b-instant",
    base_url=os.getenv("GROQ_API_URL", "https://api.groq.com/openai/v1"),
    api_key=os.getenv("GROQ_API_KEY"),
    temperature=0,
)

class Person(BaseModel):

    name: str = Field(description='Name of the person')
    age: int = Field(gt=18, description='Age of the person')
    city: str = Field(description='Name of the city the person belongs to')

parser = PydanticOutputParser(pydantic_object=Person)

template = PromptTemplate(
    template=(
        'Generate the name, age and city of a fictional {place} person. '
        'Respond with ONLY the JSON object that matches the schema below — '
        'no explanations, code blocks, or extra text.\n\n{format_instruction}'
    ),
    input_variables=['place'],
    partial_variables={'format_instruction': parser.get_format_instructions()}
)
# Build chain without parser to inspect raw model output for debugging
chain_no_parser = template | model

prompt_text = template.format(place='india')
print("FORMAT INSTRUCTIONS:\n", parser.get_format_instructions())
print("PROMPT TO MODEL:\n", prompt_text)

try:
    raw_output = chain_no_parser.invoke({'place': 'india'})
    print("RAW MODEL OUTPUT (raw object):\n", raw_output)

    # Extract plain text from various possible response objects
    def extract_text(output):
        # Plain string
        if isinstance(output, str):
            return output
        # LangChain/Message objects with `.content`
        if hasattr(output, 'content'):
            return getattr(output, 'content')
        # Mapping/dict-like responses
        try:
            if isinstance(output, dict):
                if 'content' in output:
                    return output['content']
                if 'message' in output and isinstance(output['message'], dict) and 'content' in output['message']:
                    return output['message']['content']
        except Exception:
            pass
        # Lists (e.g., multiple generations)
        try:
            if isinstance(output, list):
                parts = [extract_text(o) for o in output]
                return "\n".join([p for p in parts if p])
        except Exception:
            pass
        # Fallback to string conversion
        return str(output)

    raw_text = extract_text(raw_output)
    print("RAW MODEL TEXT:\n", raw_text)

    # Attempt to parse the extracted text
    try:
        final_result = parser.parse(raw_text)
        print("PARSED RESULT:\n", final_result)
    except Exception as e:
        print("PARSING FAILED:", e)
        # Fallback: try to extract a JSON substring from the model text
        try:
            m = re.search(r"\{.*\}", raw_text, re.S)
            if m:
                json_sub = m.group(0)
                print("ATTEMPTING TO PARSE JSON SUBSTRING:\n", json_sub)
                try:
                    parsed_json = json.loads(json_sub)
                    # feed the extracted JSON back into the pydantic parser
                    final_result = parser.parse(json.dumps(parsed_json))
                    print("PARSED RESULT FROM JSON SUBSTRING:\n", final_result)
                except Exception as e2:
                    print("FALLBACK JSON PARSE FAILED:", e2)
            else:
                print("No JSON substring found in model output.")
        except Exception as e3:
            print("Fallback extraction failed:", e3)
        print("For troubleshooting see: https://docs.langchain.com/oss/python/langchain/errors/OUTPUT_PARSING_FAILURE")
except Exception as e:
    print("MODEL CALL FAILED:", e)
    print("Ensure required packages are installed and API keys/config are set.")