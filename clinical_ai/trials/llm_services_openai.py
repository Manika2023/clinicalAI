# pip install -U langchain langchain-community langchain-openai faiss-cpu python-dotenv

from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_core.documents import Document
from langchain_community.vectorstores import FAISS
from langchain.chains import RetrievalQA
from dotenv import load_dotenv

load_dotenv()

# Load Clinical Trial Data
with open("clinical_trials.txt", "r") as f:
    text = f.read()

trials = text.split("\n---\n")
documents = [Document(page_content=trial) for trial in trials]

# Create Vector Store (OpenAI embeddings)
embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
vectorstore = FAISS.from_documents(documents, embeddings)
retriever = vectorstore.as_retriever(search_kwargs={"k": 2})

# Initialize ChatGPT model
llm = ChatOpenAI(
    model="gpt-4o-mini",  # fast + cheap; switch if needed
    temperature=0.3
)

# Retrieval QA Chain
qa_chain = RetrievalQA.from_chain_type(
    llm=llm,
    chain_type="stuff",
    retriever=retriever,
    return_source_documents=True
)

def ask_question(question: str):
    response = qa_chain.invoke({"query": question})

    sources = [doc.page_content for doc in response["source_documents"]]
    return response["result"], sources
