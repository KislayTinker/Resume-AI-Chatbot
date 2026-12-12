import os
from dotenv import load_dotenv
from langchain_groq import ChatGroq

# Load environment variables from .env file
load_dotenv()

def get_llm():
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise ValueError("GROQ_API_KEY not found. Check your .env file or Streamlit secrets.")

    return ChatGroq(
        api_key=api_key,
        model=os.getenv("GROQ_MODEL", "openai/gpt-oss-120b"),
        temperature=0.3,
        max_retries=3,
    )


# Quick test
if __name__ == "__main__":
    llm = get_llm()

    response = llm.invoke("Say hello and confirm you're working correctly in one sentence.")
    print(response.content)