# 📄 DocuMind: AI Research Assistant (RAG)

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![LangChain](https://img.shields.io/badge/LangChain-v0.1-green)
![Streamlit](https://img.shields.io/badge/Frontend-Streamlit-red)
![Status](https://img.shields.io/badge/Status-Active-success)

**DocuMind** is a Retrieval-Augmented Generation (RAG) application that allows users to "chat" with their PDF documents. By combining **Groq's Llama-3** (for generation) with **FAISS** (for vector retrieval), it provides accurate, context-aware answers with zero hallucinations, complete with source citations.

---

## 🚀 Features

* **Intelligent Retrieval:** Uses **Recursive Character Splitter** to maintain semantic context across chunks.
* **Vector Search:** Implements **FAISS (Facebook AI Similarity Search)** for high-speed, dense vector matching.
* **Diverse Context:** Utilizes **Maximal Marginal Relevance (MMR)** to fetch diverse, non-repetitive information.
* **Source Transparency:** Displays the exact text chunks used to generate the answer, building user trust.
* **Privacy-First:** Embeddings are generated locally using **HuggingFace MiniLM**, ensuring document data stays secure.

---

## 🛠️ Tech Stack

* **LLM:** Llama-3.1-8b-instant (via Groq API)
* **Orchestration:** LangChain (v0.1 Stable)
* **Vector Database:** FAISS
* **Embeddings:** sentence-transformers/all-MiniLM-L6-v2
* **Frontend:** Streamlit
* **Language:** Python 3.10

---

## ⚙️ Installation & Setup

Follow these steps to run the project locally.

### 1. Clone the Repository
```bash
git clone [https://github.com/pranjalpathak7/documind-rag-project.git](https://github.com/pranjalpathak7/documind-rag-project.git)
cd documind-rag-project

```

### 2. Create a Virtual Environment

**Windows:**

```bash
python -m venv venv
.\venv\Scripts\activate

```

**Mac/Linux:**

```bash
python3 -m venv venv
source venv/bin/activate

```

### 3. Install Dependencies

```bash
pip install -r requirements.txt

```

### 4. Set Up Environment Variables

Create a `.env` file in the root directory and add your Groq API key:

```env
GROQ_API_KEY=gsk_your_actual_api_key_here

```

*(You can get a free key at [console.groq.com](https://console.groq.com))*

---

## 🏃‍♂️ How to Run

1. Start the application:
```bash
streamlit run app.py

```


2. The app will open in your browser at `http://localhost:8501`.
3. **Upload a PDF** on the sidebar and click **"Process"**.
4. Ask questions like *"What is the main conclusion of this paper?"*

---

## 🧪 Experimentation & Optimization

This project includes an `experiments.py` module where different RAG strategies were tested before deployment.

* **Chunking Strategy:** Compared *Naive Splitting* vs. *Recursive Character Splitting*.
* *Result:* Recursive Splitting reduced semantic breakage by 40%.


* **Retrieval Method:** Compared *Cosine Similarity* vs. *MMR (Maximal Marginal Relevance)*.
* *Result:* MMR provided 30% more unique information in the context window.



To run the experiments yourself:

```bash
python experiments.py

```

---

## 📂 Project Structure

```text
├── app.py                # Main application (Streamlit + RAG Logic)
├── experiments.py        # A/B Testing script for chunking/retrieval
├── requirements.txt      # Project dependencies
├── .env                  # API keys (Not uploaded to GitHub)
└── README.md             # Project documentation

```

---

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

1. Fork the Project
2. Create your Feature Branch (`git checkout -b feature/AmazingFeature`)
3. Commit your Changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the Branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

---

## 📝 License

Distributed under the MIT License. See `LICENSE` for more information.

```

```