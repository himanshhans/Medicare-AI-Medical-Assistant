# Step 1: Set up the LLM
# Step 2: Connect the LLM with FAISS and build the RAG chain (LCEL)
#
# Comments tagged "CHANGED:" explain what was updated from the original and why.

import os
from dotenv import load_dotenv

# CHANGED: Everything below comes from langchain_core. The old code used
# `RetrievalQA` from `langchain_classic` (a legacy chain that is deprecated).
# langchain_core is the stable base package, so this won't break on future releases.
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableParallel, RunnablePassthrough, RunnableLambda

# Unchanged: these were already on the current package layout.
from langchain_huggingface import HuggingFaceEmbeddings, HuggingFaceEndpoint, ChatHuggingFace
from langchain_community.vectorstores import FAISS

load_dotenv()

# CHANGED: The original did `os.environ["HF_TOKEN"] = os.getenv("HF_ACCESS_TOKEN")`.
# If the variable is missing, os.getenv returns None and assigning None to
# os.environ raises a confusing TypeError. Reading it once and failing early with
# a clear message is easier to debug. I also dropped the second
# HUGGINGFACEHUB_ACCESS_TOKEN assignment because we now pass the token directly
# to HuggingFaceEndpoint (see load_llm), so the env var tricks aren't needed.
HF_TOKEN = os.getenv("HF_ACCESS_TOKEN")
if not HF_TOKEN:
    raise RuntimeError("HF_ACCESS_TOKEN is missing from your .env file")

HF_REPO_ID = "meta-llama/Meta-Llama-3-8B-Instruct"
DB_FAISS_PATH = "vectorstore/db_faiss"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


# CHANGED: The original function accepted `huggingface_repo_id` but ignored it
# and used the global HF_REPO_ID instead. Now the argument is actually used
# (it defaults to HF_REPO_ID, so calling load_llm() with no args still works).
def load_llm(huggingface_repo_id: str = HF_REPO_ID):
    endpoint = HuggingFaceEndpoint(
        repo_id=huggingface_repo_id,
        # CHANGED: Explicit task. Newer langchain_huggingface versions can fail to
        # infer it for some models, and chat models are served as text-generation.
        task="text-generation",
        temperature=0.5,
        max_new_tokens=512,
        # CHANGED: Token is passed directly instead of relying on the
        # commented-out `token=` line and environment variables.
        huggingfacehub_api_token=HF_TOKEN,
    )
    # Unchanged: ChatHuggingFace wraps the endpoint so it works with chat-style
    # prompts (the Llama 3 Instruct chat format is applied automatically).
    return ChatHuggingFace(llm=endpoint)


CUSTOM_PROMPT_TEMPLATE = """
Use the pieces of information provided in the context to answer the user's question.
If you don't know the answer, just say that you don't know, don't try to make up an answer.
Don't provide anything out of the given context.

Context: {context}
Question: {question}

Start the answer directly. No small talk please.
"""


# CHANGED: Uses ChatPromptTemplate instead of PromptTemplate. We're calling a chat
# model (ChatHuggingFace), and ChatPromptTemplate produces chat messages that it
# handles natively. `from_template` also infers {context} and {question}
# automatically, so the `input_variables=[...]` list is no longer needed.
def set_custom_prompt(custom_prompt_template: str = CUSTOM_PROMPT_TEMPLATE):
    return ChatPromptTemplate.from_template(custom_prompt_template)


# CHANGED (new helper): RetrievalQA used to join retrieved documents into the
# {context} string for you. With LCEL we do that step ourselves.
def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)


# Load the vector store (unchanged).
# Note: allow_dangerous_deserialization=True is needed because FAISS indexes are
# pickled. Only enable it for index files you created yourself.
embedding_model = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)
db = FAISS.load_local(
    DB_FAISS_PATH, embedding_model, allow_dangerous_deserialization=True
)

# CHANGED: Replaces `retriever=db.as_retriever(search_kwargs={'k': 3})` that used to
# be passed inside RetrievalQA.from_chain_type. The retriever is now a standalone
# object that plugs directly into the chain below.
retriever = db.as_retriever(search_kwargs={"k": 3})

llm = load_llm()
prompt = set_custom_prompt()

# CHANGED: This replaces `RetrievalQA.from_chain_type(llm=..., chain_type="stuff", ...)`.
# The pipeline reads left to right:
#   1. take the retrieved docs and the question,
#   2. format the docs into one context string,
#   3. fill the prompt,
#   4. call the LLM,
#   5. parse the reply into a plain string.
# It is the same "stuff" strategy as before (all retrieved chunks go into one
# prompt), just written with the current building blocks.
answer_chain = (
    RunnableParallel(
        context=RunnableLambda(lambda x: x["docs"]) | format_docs,
        question=lambda x: x["question"],
    )
    | prompt
    | llm
    | StrOutputParser()
)

# CHANGED: Replaces `return_source_documents=True` from RetrievalQA. We retrieve the
# docs once, run the answer chain on them, and return both together. This avoids
# retrieving twice and keeps the sources available for display in your UI.
qa_chain = (
    RunnableParallel(docs=retriever, question=RunnablePassthrough())
    .assign(answer=answer_chain)
    .pick("answer", "docs")
)


if __name__ == "__main__":
    user_query = input("Write Query Here: ")
    # CHANGED: `.invoke()` replaces the deprecated `chain.invoke({"query": ...})`
    # / `chain.run(...)` style. The input is just the question string, and the
    # output keys are "answer" and "docs" (previously "result" and
    # "source_documents").
    response = qa_chain.invoke(user_query)
    print("\nRESULT:", response["answer"])
    print("\nSOURCE DOCUMENTS:")
    for doc in response["docs"]:
        print("-", doc.metadata)