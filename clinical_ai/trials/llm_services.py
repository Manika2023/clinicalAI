# Import chat wrapper for Hugging Face LLMs (makes them work like chat models in LangChain)
from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint

# Document object = LangChain’s standard format for storing text + metadata
from langchain_core.documents import Document

# FAISS = vector database used to store embeddings and perform similarity search
from langchain_community.vectorstores import FAISS

# Embedding model from Hugging Face to convert text → vectors
from langchain_community.embeddings import HuggingFaceEmbeddings

# Load environment variables (used to read HF API key from .env file)
from dotenv import load_dotenv

# RetrievalQA chain = combines retriever + LLM to answer questions
from langchain_classic.chains.retrieval_qa.base import RetrievalQA



# Load API keys and environment variables
load_dotenv()  # Loads HUGGINGFACEHUB_API_TOKEN from .env

# STEP 1: Load Clinical Trial Text Data

# Reads a text file that contains multiple clinical trial entries
with open("clinical_trials.txt", "r") as f:
    text = f.read()

# Split trials using a custom separator (---)
# Each section becomes an independent knowledge chunk
trials = text.split("\n---\n")

# Convert each trial into a LangChain Document object
# page_content = actual text stored in the vector database
documents = [Document(page_content=trial) for trial in trials]



# STEP 2: Create Vector Store (FAISS)

# This embedding model converts text into 384-dimensional vectors
# "all-MiniLM-L6-v2" is fast, lightweight, and good for semantic search
embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

# Create FAISS index from the documents
# This stores vector embeddings for similarity search
vectorstore = FAISS.from_documents(documents, embeddings)

# Create retriever interface from FAISS
# k=2 means retrieve top 2 most relevant trials per question
retriever = vectorstore.as_retriever(search_kwargs={"k": 2})



# STEP 3: Initialize Hugging Face LLM (Generator)

# This connects to the hosted Mistral-7B-Instruct model via HF Inference API
llm = HuggingFaceEndpoint(
    repo_id="mistralai/Mistral-7B-Instruct-v0.2",  # Model name on Hugging Face
    task="text-generation",                       # Type of task
    max_new_tokens=200,                           # Max length of generated answer
    temperature=0.3                               # Lower = more factual, less creative
)

# Wrap the raw endpoint in a Chat model interface for LangChain
model = ChatHuggingFace(llm=llm)


# STEP 4: Build Retrieval QA Chain (RAG Pipeline)

# "stuff" chain type = puts retrieved documents directly into the LLM prompt
qa_chain = RetrievalQA.from_chain_type(
    llm=model,                        # The language model
    chain_type="stuff",               # Simple prompt stuffing approach
    retriever=retriever,              # Vector search retriever
    return_source_documents=True      # Return docs used for transparency
)



# STEP 5: Function to Ask Questions

def ask_question(question: str):
    """
    Takes a user question about clinical trials,
    retrieves relevant trials, and generates an answer.
    """

    # Send query through the Retrieval QA chain
    response = qa_chain.invoke({"query": question})

    # Extract the source documents that were used
    sources = [doc.page_content for doc in response["source_documents"]]

    # Return model answer + supporting trial texts
    return response["result"], sources
