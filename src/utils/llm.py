# import os
# from langchain_groq import ChatGroq
# from dotenv import load_dotenv
# load_dotenv()
# api_key=os.getenv("GROQ_API_KEY")
# model_name=os.getenv("GROQ_MODEL")
# llm = ChatGroq(
#     model=model_name,
#     temperature=0,
#     max_tokens=None,
#     reasoning_format="parsed",
#     timeout=None,
#     max_retries=2,
#     groq_api_key=api_key
# )


# if __name__ == "__main__":
#     response = llm.invoke("What is Retrieval Augmented Generation?")
#     print(response)