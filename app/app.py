"""
F1 Conversational AI Chatbot - Streamlit Interface
Uses semantic search with sentence embeddings to answer F1 questions.
"""
import streamlit as st
import sys
from pathlib import Path

# Add project root to Python path
project_root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(project_root))

from core.semantic_search import semantic_search

# ---------------- Streamlit UI ----------------
st.set_page_config(page_title="F1 Chatbot", page_icon="🏎️", layout="wide")
st.title("🏎️ F1 Conversational AI Chatbot")
st.markdown("Ask questions about Formula 1 drivers, races, constructors, circuits, and results!")

# Sidebar for settings
with st.sidebar:
    st.header("Settings")
    show_scores = st.checkbox("Show similarity scores", value=False, help="Display cosine similarity scores for debugging")
    top_k = st.slider("Number of facts to retrieve", min_value=1, max_value=10, value=5)
    threshold = st.slider("Similarity threshold", min_value=0.0, max_value=1.0, value=0.3, step=0.05)

if "history" not in st.session_state:
    st.session_state["history"] = []

# Main input area
user_input = st.text_input("Ask a question about Formula 1:", placeholder="e.g., Who won the Bahrain Grand Prix in 2021?")

col1, col2 = st.columns([1, 10])
with col1:
    ask_button = st.button("Ask", type="primary")
with col2:
    if st.button("Clear History"):
        st.session_state["history"] = []
        st.rerun()

if ask_button and user_input.strip() != "":
    try:
        # Perform semantic search
        results = semantic_search(user_input, top_k=top_k, threshold=threshold)
        
        if results:
            # Format answer with facts
            answer_parts = []
            for i, (fact, score) in enumerate(results, 1):
                if show_scores:
                    answer_parts.append(f"{i}. {fact} (score: {score:.3f})")
                else:
                    answer_parts.append(f"{i}. {fact}")
            
            answer = "\n\n".join(answer_parts)
            
            # Add summary if multiple facts
            if len(results) > 1:
                summary = f"\n\n*Found {len(results)} relevant fact(s) for your query.*"
                answer += summary
        else:
            answer = "Sorry, I couldn't find relevant information for that question. Try asking about:\n- Race winners (e.g., 'Who won the Bahrain Grand Prix in 2021?')\n- Drivers and teams (e.g., 'Which team does Lewis Hamilton drive for?')\n- Circuit locations (e.g., 'Where is the Silverstone circuit located?')\n- Driver points and standings"
        
    except FileNotFoundError as e:
        answer = f"❌ **Error:** {str(e)}\n\nPlease run `python core/embedder.py` first to generate embeddings."
    except Exception as e:
        answer = f"❌ **Error:** {str(e)}"

    st.session_state["history"].append(("You", user_input))
    st.session_state["history"].append(("F1 Bot", answer))

# Display chat history
st.markdown("---")
st.subheader("Chat History")

if not st.session_state["history"]:
    st.info("👆 Start by asking a question above!")
else:
    for sender, msg in st.session_state["history"]:
        if sender == "You":
            st.markdown(f"**{sender}:** {msg}")
        else:
            st.markdown(f"**{sender}:** {msg}")
        st.markdown("---")
