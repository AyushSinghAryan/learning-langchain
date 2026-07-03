from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint

from dotenv import load_dotenv
import os
load_dotenv()
hf_token = (
    os.getenv("HUGGING_FACE_API_ACCESS_TOKEN")
    or os.getenv("HUGGING_FACE_API_ACESS_TOkEN")
    or os.getenv("HUGGINGFACEHUB_API_TOKEN")
    or os.getenv("HF_TOKEN")
)
if not hf_token:
    raise ValueError(
        "Set one of these env vars in your .env file: "
        "HUGGING_FACE_API_ACCESS_TOKEN, HUGGINGFACEHUB_API_TOKEN, or HF_TOKEN"
    )

llm = HuggingFaceEndpoint(
    repo_id="Qwen/Qwen2.5-7B-Instruct",
    task="text-generation",
    huggingfacehub_api_token=hf_token,
)

model = ChatHuggingFace(
    llm=llm
)

result = model.invoke("what is the capital of India?")
print(result.content)