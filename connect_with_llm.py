import os
from dotenv import load_dotenv
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableParallel, RunnablePassthrough, RunnableLambda
from langchain_huggingface import HuggingFaceEmbeddings, HuggingFaceEndpoint
from langchain_groq import ChatGroq
from langchain_community.vectorstores import FAISS

load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
if not GROQ_API_KEY:
    raise RuntimeError("GROQ_API_KEY is missing from your .env file")

GROQ_MODEL = "qwen/qwen3.8-27b"
DB_FAISS_PATH = "vectorstore/db_faiss"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

def load_llm(model_name: str = GROQ_MODEL):
    return ChatGroq(
        model=model_name,
        temperature=0.5,
        max_tokens=512,
        api_key=GROQ_API_KEY,
    )

CUSTOM_PROMPT_TEMPLATE = """
Use the pieces of information provided in the context to answer the user's question.
If you don't know the answer, just say that you don't know, don't try to make up an answer.
Don't provide anything out of the given context.

Context: {context}
Question: {question}

Start the answer directly. No small talk please.
"""
def set_custom_prompt(custom_prompt_template: str = CUSTOM_PROMPT_TEMPLATE):
    return ChatPromptTemplate.from_template(custom_prompt_template)

def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)

embedding_model = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)
db = FAISS.load_local(
    DB_FAISS_PATH, embedding_model, allow_dangerous_deserialization=True
)

retriever = db.as_retriever(search_kwargs={"k": 3})

llm = load_llm()
prompt = set_custom_prompt()

answer_chain = (
    RunnableParallel(
        context=RunnableLambda(lambda x: x["docs"]) | format_docs,
        question=lambda x: x["question"],
    )
    | prompt
    | llm
    | StrOutputParser()
)

qa_chain = (
    RunnableParallel(docs=retriever, question=RunnablePassthrough())
    .assign(answer=answer_chain)
    .pick(["answer", "docs"])
)


if __name__ == "__main__":
    user_query = input("Write Query Here: ")
    response = qa_chain.invoke(user_query)
    print("\nRESULT:", response["answer"])
    print("\nSOURCE DOCUMENTS:")
    for doc in response["docs"]:
        print("-", doc.metadata)
