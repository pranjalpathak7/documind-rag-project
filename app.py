import streamlit as st
import os
from langchain_groq import ChatGroq
from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain.chains import RetrievalQA
from dotenv import load_dotenv

# Load API Keys
load_dotenv()
groq_api_key = os.getenv("GROQ_API_KEY")

# --- CONFIGURATION (Based on Experiments) ---
CHUNK_SIZE = 1000       # Selected based on experiment A/B testing
CHUNK_OVERLAP = 200     # Preserves context at boundaries
RETRIEVER_TYPE = "mmr"  # Selected for better diversity of answers
MODEL_NAME = "llama3-8b-8192" 

# --- UI SETUP ---
st.set_page_config(page_title="RAG Architect", layout="wide")
st.title("🧠 RAG System with Optimized Retrieval")
st.caption("Architecture: Recursive Chunking -> FAISS Vector Store -> Llama3 Generation")

# --- SIDEBAR: UPLOAD & PROCESS ---
with st.sidebar:
    st.header("1. Ingest Data")
    uploaded_file = st.file_uploader("Upload PDF", type="pdf")
    
    if uploaded_file and "vector_store" not in st.session_state:
        with st.spinner("Processing... (Chunking & Embedding)"):
            # Save temp file
            with open("temp.pdf", "wb") as f:
                f.write(uploaded_file.getbuffer())
            
            # 1. Load
            loader = PyPDFLoader("temp.pdf")
            docs = loader.load()
            
            # 2. Split (Optimized Strategy)
            text_splitter = RecursiveCharacterTextSplitter(
                chunk_size=CHUNK_SIZE, 
                chunk_overlap=CHUNK_OVERLAP
            )
            splits = text_splitter.split_documents(docs)
            
            # 3. Embed & Store
            embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
            vector_store = FAISS.from_documents(splits, embeddings)
            
            st.session_state.vector_store = vector_store
            st.success(f"Indexed {len(splits)} chunks!")

# --- MAIN CHAT INTERFACE ---
if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

if prompt := st.chat_input("Ask about the document..."):
    # Check if DB is ready
    if "vector_store" not in st.session_state:
        st.error("Please upload a document first.")
    else:
        # Display User Message
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        # Generate Response
        with st.chat_message("assistant"):
            vector_store = st.session_state.vector_store
            
            # Initialize LLM
            llm = ChatGroq(api_key=groq_api_key, model_name="llama-3.1-8b-instant", temperature=0.1)
            
            # Setup Retriever (Using MMR based on experiment results)
            retriever = vector_store.as_retriever(
                search_type=RETRIEVER_TYPE, 
                search_kwargs={"k": 4, "fetch_k": 20}
            )
            
            qa_chain = RetrievalQA.from_chain_type(
                llm=llm, 
                chain_type="stuff", 
                retriever=retriever,
                return_source_documents=True
            )
            
            # Run Chain
            response = qa_chain.invoke({"query": prompt})
            result_text = response["result"]
            source_docs = response["source_documents"]
            
            st.markdown(result_text)
            
            # Show "Thought Process" (Sources)
            with st.expander("🔍 See Retrieved Context (Evidence)"):
                for i, doc in enumerate(source_docs):
                    st.markdown(f"**Source {i+1}:** {doc.page_content[:300]}...")

        st.session_state.messages.append({"role": "assistant", "content": result_text})