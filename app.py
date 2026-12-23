import os
import re
import hashlib
from typing import List, Dict

import faiss
import numpy as np
import streamlit as st
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
from groq import Groq

# ----------------------------- Page setup ---------------------------------
st.set_page_config(
    page_title="DocuMind AI | Chat with your PDF",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&display=swap');
html, body, [class*="css"] {font-family:'DM Sans',sans-serif;}
.stApp {
  background: radial-gradient(circle at 8% 5%, rgba(111,66,193,.15), transparent 27%),
              radial-gradient(circle at 92% 15%, rgba(0,190,180,.12), transparent 25%),
              linear-gradient(135deg,#0b1020 0%,#101a32 55%,#111827 100%);
  color:#f4f7ff;
}
[data-testid="stSidebar"] {
  background:linear-gradient(180deg,#111a31 0%,#17233d 100%);
  border-right:1px solid rgba(255,255,255,.09);
}
.block-container {padding-top:2rem;max-width:1200px;}
.hero {
  padding:2rem 2.2rem;border-radius:24px;
  background:linear-gradient(115deg,rgba(108,75,220,.30),rgba(0,190,180,.16));
  border:1px solid rgba(255,255,255,.14);
  box-shadow:0 18px 55px rgba(0,0,0,.22);
  animation: rise .7s ease-out;
}
.hero h1 {font-size:2.55rem;line-height:1.12;margin:0;color:#fff;font-weight:800;}
.hero p {color:#c8d4ef;font-size:1.04rem;margin:.75rem 0 0;}
@keyframes rise {from{opacity:0;transform:translateY(14px)}to{opacity:1;transform:translateY(0)}}
@keyframes glow {0%,100%{box-shadow:0 0 0 rgba(0,210,190,0)}50%{box-shadow:0 0 22px rgba(0,210,190,.22)}}
.badge {
 display:inline-block;padding:6px 11px;border-radius:999px;
 background:rgba(0,210,190,.13);border:1px solid rgba(0,210,190,.35);
 color:#73f2df;font-size:.78rem;font-weight:700;letter-spacing:.04em;
}
.metric {
 padding:15px 17px;border-radius:16px;background:rgba(255,255,255,.055);
 border:1px solid rgba(255,255,255,.10);min-height:90px;
}
.metric b {font-size:1.45rem;color:#fff;display:block;}
.metric span {font-size:.82rem;color:#aebbd5;}
div.stButton>button {
 border:0;border-radius:12px;font-weight:700;color:white;
 background:linear-gradient(100deg,#7257e8,#11b9ad);
 transition:transform .2s ease,filter .2s ease;
}
div.stButton>button:hover {transform:translateY(-2px);filter:brightness(1.12);color:white;}
.stTextInput input,.stTextArea textarea,.stSelectbox div[data-baseweb="select"] {
 background:rgba(255,255,255,.07);color:#fff;border-radius:10px;
}
div[data-testid="stChatMessage"] {
 background:rgba(255,255,255,.055);border:1px solid rgba(255,255,255,.08);
 border-radius:16px;padding:12px;
}
.small-muted {color:#aab8d2;font-size:.86rem;}
hr {border-color:rgba(255,255,255,.12);}
@media(max-width:700px){.hero{padding:1.4rem}.hero h1{font-size:1.8rem}.block-container{padding:1rem}}
</style>
""", unsafe_allow_html=True)

# ----------------------------- Helpers ------------------------------------
DEFAULT_MODEL = "openai/gpt-oss-20b"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
MAX_PDF_MB = 20

@st.cache_resource(show_spinner="Loading open-source embedding model...")
def load_embedder(model_name: str):
    return SentenceTransformer(model_name, device="cpu")

def extract_pdf(uploaded_file) -> List[Dict]:
    reader = PdfReader(uploaded_file)
    pages = []
    for page_no, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        text = re.sub(r"[ \t]+", " ", text)
        text = re.sub(r"\n{3,}", "\n\n", text).strip()
        if text:
            pages.append({"page": page_no, "text": text})
    return pages

def split_into_chunks(pages: List[Dict], chunk_size: int = 850, overlap: int = 140) -> List[Dict]:
    """Character-based chunking. Tokenization happens in the embedding model."""
    chunks = []
    for page in pages:
        text = page["text"]
        start = 0
        while start < len(text):
            end = min(start + chunk_size, len(text))
            piece = text[start:end].strip()
            if piece:
                chunks.append({"text": piece, "page": page["page"]})
            if end >= len(text):
                break
            start = max(0, end - overlap)
    return chunks

def build_vector_index(chunks: List[Dict], embedder):
    texts = [c["text"] for c in chunks]
    vectors = embedder.encode(
        texts, convert_to_numpy=True, normalize_embeddings=True,
        show_progress_bar=False, batch_size=32
    ).astype("float32")
    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(vectors)
    return index

def retrieve(question: str, index, chunks: List[Dict], embedder, top_k: int = 5):
    query_vector = embedder.encode(
        [question], convert_to_numpy=True, normalize_embeddings=True
    ).astype("float32")
    scores, ids = index.search(query_vector, min(top_k, len(chunks)))
    results = []
    for score, idx in zip(scores[0], ids[0]):
        if idx >= 0:
            item = dict(chunks[int(idx)])
            item["score"] = float(score)
            results.append(item)
    return results

def ask_groq(api_key: str, model: str, question: str, context_items: List[Dict]) -> str:
    client = Groq(api_key=api_key)
    context = "\n\n".join(
        f"[Page {item['page']} | relevance {item['score']:.3f}]\n{item['text']}"
        for item in context_items
    )
    system_prompt = (
        "You are DocuMind, a careful PDF question-answering assistant. "
        "Answer using only the supplied document context. If the answer is not "
        "supported by the context, say that you could not find it in the uploaded PDF. "
        "Do not invent page references. Be clear and concise."
    )
    response = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": f"DOCUMENT CONTEXT:\n{context}\n\nQUESTION:\n{question}"},
        ],
        temperature=0.2,
        max_tokens=1200,
    )
    return response.choices[0].message.content or "No response returned."

# ----------------------------- Sidebar ------------------------------------
with st.sidebar:
    st.markdown("## ⚙️ Workspace settings")
    st.markdown('<span class="badge">GROQ • OPEN-WEIGHT MODELS</span>', unsafe_allow_html=True)
    st.markdown("### API configuration")
    secret_key = ""
    try:
        secret_key = st.secrets.get("GROQ_API_KEY", "")
    except Exception:
        pass
    secret_key = secret_key or os.getenv("GROQ_API_KEY", "")
    api_key = st.text_input(
        "Groq API key",
        value="",
        type="password",
        placeholder="Paste your own key if needed",
        help="Your typed key is kept in this browser session only. It is not saved to the repository.",
    )
    if not api_key:
        api_key = secret_key
        if secret_key:
            st.caption("Using the app owner's configured key.")
        else:
            st.caption("Add your own key to start. Create one at console.groq.com.")
    model_name = st.text_input(
        "Model ID",
        value=DEFAULT_MODEL,
        help="Enter a currently supported Groq model ID, e.g. openai/gpt-oss-20b or openai/gpt-oss-120b.",
    )
    st.markdown("---")
    st.markdown("### Retrieval settings")
    top_k = st.slider("Chunks to retrieve", 2, 8, 5)
    chunk_size = st.slider("Chunk size (characters)", 500, 1400, 850, 50)
    overlap = st.slider("Chunk overlap", 50, 300, 140, 10)
    st.markdown("---")
    st.markdown("### About")
    st.markdown(
        '<p class="small-muted">PDF text extraction • chunking • semantic embeddings • FAISS vector search • Groq chat completion</p>',
        unsafe_allow_html=True,
    )
    st.caption("Tip: scanned/image-only PDFs need OCR; this starter app extracts selectable PDF text.")

# ----------------------------- Main UI ------------------------------------
st.markdown("""
<div class="hero">
  <span class="badge">YOUR DOCUMENT • YOUR ANSWERS</span>
  <h1>🧠 DocuMind AI</h1>
  <p>Upload a PDF, build a private semantic search index, and ask questions grounded in your document.</p>
</div>
""", unsafe_allow_html=True)

st.write("")
left, right = st.columns([1.05, 1.45], gap="large")

with left:
    st.markdown("### 📄 1. Upload your document")
    uploaded = st.file_uploader("Choose a PDF file", type=["pdf"], help=f"Maximum file size: {MAX_PDF_MB} MB")
    if uploaded:
        st.caption(f"Selected: **{uploaded.name}** • {uploaded.size / (1024*1024):.2f} MB")
    process_clicked = st.button("✨ Process PDF & build knowledge base", use_container_width=True, disabled=uploaded is None)

    if process_clicked and uploaded:
        if uploaded.size > MAX_PDF_MB * 1024 * 1024:
            st.error(f"Please upload a PDF smaller than {MAX_PDF_MB} MB.")
        else:
            try:
                with st.status("Preparing your document...", expanded=True) as status:
                    st.write("Extracting selectable text from PDF pages...")
                    pages = extract_pdf(uploaded)
                    if not pages:
                        raise ValueError("No selectable text was found. This may be a scanned PDF; OCR is not included in this starter version.")
                    st.write(f"Extracted text from {len(pages)} pages.")
                    st.write("Splitting text into overlapping chunks...")
                    chunks = split_into_chunks(pages, chunk_size, overlap)
                    if not chunks:
                        raise ValueError("The PDF did not produce any text chunks.")
                    st.write(f"Created {len(chunks)} chunks.")
                    st.write("Loading embedding model and building FAISS index...")
                    embedder = load_embedder(EMBEDDING_MODEL)
                    index = build_vector_index(chunks, embedder)
                    fingerprint = hashlib.sha256(uploaded.getvalue()).hexdigest()
                    st.session_state["doc_data"] = {
                        "name": uploaded.name, "pages": pages, "chunks": chunks,
                        "index": index, "fingerprint": fingerprint,
                    }
                    st.session_state["chat_history"] = []
                    status.update(label="Knowledge base is ready!", state="complete", expanded=False)
                st.success("Your PDF is ready. Ask a question on the right.")
            except Exception as exc:
                st.error(f"Could not process this PDF: {exc}")

with right:
    st.markdown("### 💬 2. Chat with your PDF")
    doc_data = st.session_state.get("doc_data")
    if doc_data:
        st.markdown(
            f'<div class="metric"><b>🟢 {doc_data["name"]}</b><span>Knowledge base loaded • {len(doc_data["pages"])} pages • {len(doc_data["chunks"])} chunks</span></div>',
            unsafe_allow_html=True,
        )
        st.write("")
        if st.button("🗑️ Clear document and chat", use_container_width=False):
            st.session_state.pop("doc_data", None)
            st.session_state["chat_history"] = []
            st.rerun()

        for message in st.session_state.get("chat_history", []):
            with st.chat_message(message["role"]):
                st.markdown(message["content"])
                if message.get("sources"):
                    with st.expander("View retrieved PDF sources"):
                        for src in message["sources"]:
                            st.markdown(f"**Page {src['page']}** · relevance `{src['score']:.3f}`")
                            st.write(src["text"])

        question = st.chat_input("Ask something about your PDF...")
        if question:
            if not api_key:
                st.warning("Enter a Groq API key in the sidebar first.")
            elif not model_name.strip():
                st.warning("Enter a model ID in the sidebar.")
            else:
                st.session_state.setdefault("chat_history", []).append(
                    {"role": "user", "content": question}
                )
                with st.chat_message("user"):
                    st.markdown(question)
                with st.chat_message("assistant"):
                    with st.spinner("Searching your document and generating an answer..."):
                        try:
                            embedder = load_embedder(EMBEDDING_MODEL)
                            matches = retrieve(question, doc_data["index"], doc_data["chunks"], embedder, top_k)
                            answer = ask_groq(api_key, model_name.strip(), question, matches)
                            st.markdown(answer)
                            with st.expander("View retrieved PDF sources"):
                                for src in matches:
                                    st.markdown(f"**Page {src['page']}** · relevance `{src['score']:.3f}`")
                                    st.write(src["text"])
                            st.session_state["chat_history"].append(
                                {"role": "assistant", "content": answer, "sources": matches}
                            )
                        except Exception as exc:
                            st.error(f"Request failed: {exc}")
                            st.info("Check that your API key is valid and the model ID is currently available in your Groq account.")
    else:
        st.markdown("""
        <div class="metric">
          <b>✨ Your chat will appear here</b>
          <span>Upload and process a PDF to activate document question answering.</span>
        </div>
        """, unsafe_allow_html=True)
        st.write("")
        st.markdown("**How it works**")
        st.markdown("1. Extract text from PDF pages\n2. Split text into overlapping chunks\n3. Create local semantic embeddings\n4. Store vectors in a FAISS index\n5. Retrieve relevant passages and ask the Groq model")

st.markdown("---")
st.markdown(
    '<p class="small-muted" style="text-align:center">Built with Streamlit • FAISS • Sentence Transformers • Groq · PDF content is processed in app memory and is not intentionally persisted by this code.</p>',
    unsafe_allow_html=True,
)
