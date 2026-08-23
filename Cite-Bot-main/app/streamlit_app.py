import streamlit as st
import os
import sys

# Add project root to sys.path for imports
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.pipeline import process_document_for_embeddings
from src.llm import answer_query_with_llm

# Folder to save uploaded PDFs
UPLOAD_DIR = "uploaded_docs"
os.makedirs(UPLOAD_DIR, exist_ok=True)

# Page configuration
st.set_page_config(
    page_title="CiteBot - Intelligent Document Q&A",
    page_icon="📄",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for premium typography and layout styling
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@300;400;500;600;700&display=swap');
    
    /* Font family overrides */
    html, body, [data-testid="stSidebar"] {
        font-family: 'Plus Jakarta Sans', sans-serif;
    }
    
    /* Title text gradient */
    .title-gradient {
        background: linear-gradient(135deg, #6366f1 0%, #a855f7 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-size: 2.8rem;
        font-weight: 700;
        margin-bottom: 0rem;
    }
    
    /* Subtitle styling */
    .subtitle {
        color: #64748b;
        font-size: 1.1rem;
        margin-bottom: 2rem;
        font-weight: 400;
    }
</style>
""", unsafe_allow_html=True)

# Helper function to retrieve chunks and similarity scores across selected files
def retrieve_relevant_chunks_multi(query, filenames, top_k=3):
    from sentence_transformers import util
    import numpy as np
    import pickle
    from src.retrieve import model, EMBEDDING_DIR
    
    query_embedding = model.encode([query])
    all_chunks = []
    
    for filename in filenames:
        emb_path = os.path.join(EMBEDDING_DIR, f"{os.path.splitext(filename)[0]}_embeddings.pkl")
        if not os.path.exists(emb_path):
            continue
        with open(emb_path, "rb") as f:
            chunks, doc_embeddings = pickle.load(f)
        if len(chunks) == 0:
            continue
            
        scores = util.cos_sim(query_embedding, doc_embeddings)[0].cpu().numpy()
        for chunk, score in zip(chunks, scores):
            all_chunks.append({
                "chunk": chunk,
                "score": float(score),
                "source": filename
            })
            
    if not all_chunks:
        return [], []
        
    # Sort all chunks by similarity score descending
    all_chunks.sort(key=lambda x: x["score"], reverse=True)
    top_results = all_chunks[:top_k]
    
    return [res["chunk"] for res in top_results], top_results

def main():
    # --- Sidebar Setup ---
    with st.sidebar:
        st.markdown("<h2 style='margin: 0; padding: 0;'>📄 CiteBot</h2>", unsafe_allow_html=True)
        st.markdown("<p style='color: #64748b; font-size: 0.85rem; margin-top: 5px; margin-bottom: 0px;'>Context-Aware Q&A Assistant</p>", unsafe_allow_html=True)
        st.markdown("---")
        
        # LLM Model Selector
        st.subheader("⚙️ Model Configuration")
        model_options = {
            "Meta Llama 3.3 70B (Instruct)": "meta-llama/llama-3.3-70b-instruct",
            "DeepSeek V3": "deepseek/deepseek-chat",
            "Google Gemini 2.5 Flash": "google/gemini-2.5-flash",
            "Anthropic Claude 3.5 Sonnet": "anthropic/claude-3.5-sonnet"
        }
        selected_model_name = st.selectbox(
            "Select LLM Model",
            options=list(model_options.keys())
        )
        selected_model_id = model_options[selected_model_name]
        
        # Context chunk slider
        top_k = st.slider("Source Chunks to Retrieve (k)", min_value=1, max_value=8, value=3)
        
        st.markdown("---")
        st.subheader("📁 Document Manager")
        
        # 1. Existing PDFs selection
        existing_files = [f for f in os.listdir(UPLOAD_DIR) if f.endswith(".pdf")]
        selected_files = st.multiselect(
            "Select active documents",
            options=existing_files,
            help="Select one or more documents to query against."
        )
        
        # 2. Upload new PDFs
        uploaded_files = st.file_uploader(
            "Upload new documents (.pdf)",
            type=["pdf"],
            accept_multiple_files=True
        )
        
        # Process and save newly uploaded files
        if uploaded_files:
            for f in uploaded_files:
                save_path = os.path.join(UPLOAD_DIR, f.name)
                with open(save_path, "wb") as file_out:
                    file_out.write(f.read())
                st.sidebar.success(f"Uploaded: {f.name}")
                if f.name not in selected_files:
                    selected_files.append(f.name)

    # --- Main Screen Setup ---
    st.markdown("<h1 class='title-gradient'>CiteBot</h1>", unsafe_allow_html=True)
    st.markdown("<p class='subtitle'>Perform search and get precise, cited answers from your personal PDF repository.</p>", unsafe_allow_html=True)

    if not selected_files:
        st.info("💡 **Getting Started:** Select or upload PDF documents in the sidebar to begin querying.")
        return

    # Process files if they need embedding generation
    unprocessed_files = []
    from src.retrieve import EMBEDDING_DIR
    for fname in selected_files:
        emb_path = os.path.join(EMBEDDING_DIR, f"{os.path.splitext(fname)[0]}_embeddings.pkl")
        if not os.path.exists(emb_path):
            unprocessed_files.append(fname)

    if unprocessed_files:
        with st.status("🛠️ Generating embeddings for new documents...", expanded=True) as status:
            for fname in unprocessed_files:
                st.write(f"Analyzing and embedding `{fname}`...")
                path = os.path.join(UPLOAD_DIR, fname)
                try:
                    process_document_for_embeddings(path, fname)
                    st.write(f"✅ Generated embeddings for `{fname}`")
                except Exception as e:
                    st.error(f"Failed to process `{fname}`: {e}")
            status.update(label="Document processing completed!", state="complete", expanded=False)

    # Query scope
    st.subheader("🔍 Query & Search")
    
    # Let user select whether to query all selected files or a specific one
    scope_options = ["All Selected Documents"] + selected_files
    query_scope = st.selectbox(
        "Choose Query Scope",
        options=scope_options,
        help="Select if you want to ask questions across all selected documents or target a specific one."
    )
    
    target_files = selected_files if query_scope == "All Selected Documents" else [query_scope]
    
    # Single unified search bar
    query = st.text_input(
        "Ask a question",
        placeholder=f"e.g., What are the main findings in {'these documents' if len(target_files) > 1 else target_files[0]}?",
        key="global_query"
    )
    
    if st.button("Generate Answer", type="primary", use_container_width=True) and query.strip():
        with st.spinner("Searching through documents and generating answer..."):
            try:
                # Retrieve top chunks from all target files
                context_chunks, full_results = retrieve_relevant_chunks_multi(query, target_files, top_k=top_k)
                
                if not context_chunks:
                    st.warning("⚠️ No text content or embeddings found in the selected documents.")
                else:
                    # Run LLM prediction
                    answer = answer_query_with_llm(query, context_chunks, model_name=selected_model_id)
                    
                    # Display Answer using Streamlit's native chat message component
                    st.markdown("### 🤖 Answer")
                    with st.chat_message("assistant"):
                        st.markdown(answer)
            except Exception as e:
                st.error(f"An error occurred while answering your query: {e}")

if __name__ == "__main__":
    main()
