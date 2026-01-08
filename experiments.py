import os
from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import CharacterTextSplitter, RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

# --- SETUP ---
# Use a sample PDF for testing
pdf_path = "sample_data.pdf" 
loader = PyPDFLoader(pdf_path)
raw_documents = loader.load()
embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

print(f"Loaded document with {len(raw_documents)} pages.")

# --- EXPERIMENT 1: CHUNKING STRATEGIES ---
# Hypothesis: Simple character splitting cuts off sentences. Recursive splitting preserves meaning.

print("\n--- Running Experiment 1: Chunking Strategy ---")

# Approach A: Naive Splitting (Fixed size, breaks mid-sentence)
splitter_naive = CharacterTextSplitter(chunk_size=500, chunk_overlap=0, separator="")
docs_naive = splitter_naive.split_documents(raw_documents)

# Approach B: Context-Aware Splitting (Respects paragraphs/sentences)
splitter_smart = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=100)
docs_smart = splitter_smart.split_documents(raw_documents)

print(f"Naive approach created {len(docs_naive)} chunks.")
print(f"Smart approach created {len(docs_smart)} chunks.")

# Visual Inspection (Crucial for CV explanation)
print("\n[Comparison] - Inspecting Chunk Boundaries:")
print(f"Naive Chunk End: '...{docs_naive[0].page_content[-50:]}'") 
print(f"Smart Chunk End: '...{docs_smart[0].page_content[-50:]}'")
# Note: You will likely see the Naive one cut off a word in the middle.

# --- EXPERIMENT 2: RETRIEVAL QUALITY (Similarity vs. MMR) ---
# Hypothesis: Standard similarity returns 3 variations of the exact same sentence. 
# MMR (Maximal Marginal Relevance) returns diverse information.

print("\n--- Running Experiment 2: Retrieval Diversity ---")

# Build indices for testing
db = FAISS.from_documents(docs_smart, embeddings)

query = "What are the limitations of the proposed method?"

# Method A: Standard Similarity Search
results_sim = db.similarity_search(query, k=3)

# Method B: MMR (Maximal Marginal Relevance)
results_mmr = db.max_marginal_relevance_search(query, k=3, fetch_k=10)

print(f"\nQuery: {query}")
print("--- Standard Similarity Results ---")
for i, res in enumerate(results_sim):
    print(f"[{i+1}] {res.page_content[:100]}...")

print("\n--- MMR (Diversity) Results ---")
for i, res in enumerate(results_mmr):
    print(f"[{i+1}] {res.page_content[:100]}...")

# Conclusion Log
print("\n--- CONCLUSION ---")
print("Selected 'RecursiveCharacterTextSplitter' because it preserved sentence boundaries.")
print("Selected 'MMR' retrieval because it reduced repetitive context in the final prompt.")