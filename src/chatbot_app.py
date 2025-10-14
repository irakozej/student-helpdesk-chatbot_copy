# src/chatbot_app.py

import streamlit as st
import torch
from transformers import T5Tokenizer, T5ForConditionalGeneration

# ---------------------------
# Model path
# ---------------------------
MODEL_PATH = "models/t5_finetuned_helpdesk"

# ---------------------------
# Load model and tokenizer
# ---------------------------
@st.cache_resource
def load_model():
    tokenizer = T5Tokenizer.from_pretrained(MODEL_PATH)
    model = T5ForConditionalGeneration.from_pretrained(MODEL_PATH, from_tf=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    return tokenizer, model, device

tokenizer, model, device = load_model()

# ---------------------------
# Chatbot response
# ---------------------------
def generate_response(user_input):
    if not user_input.strip():
        return "Please enter a question."

    input_ids = tokenizer.encode(user_input, return_tensors="pt").to(device)
    output_ids = model.generate(
        input_ids,
        max_length=64,
        num_beams=3,
        early_stopping=True
    )
    response = tokenizer.decode(output_ids[0], skip_special_tokens=True)
    return response

# ---------------------------
# Streamlit Interface
# ---------------------------
st.set_page_config(page_title="Student Helpdesk Chatbot", page_icon="🎓")

st.title("🎓 Student Helpdesk Chatbot")
st.write("Ask me anything related to **student services, exams, fees, or technical support.**")

# Initialize chat history
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

# Input area
user_input = st.text_input("Type your question here:")

# Buttons
col1, col2 = st.columns([4, 1])
with col1:
    ask_btn = st.button("Ask")
with col2:
    clear_btn = st.button("🗑️ Clear Chat")

# Handle Ask button
if ask_btn and user_input:
    with st.spinner("Thinking..."):
        answer = generate_response(user_input)
        # Save to session history
        st.session_state.chat_history.append(("You", user_input))
        st.session_state.chat_history.append(("Bot", answer))

# Handle Clear Chat
if clear_btn:
    st.session_state.chat_history = []
    st.success("Chat history cleared!")

# Display chat history
st.markdown("### 💬 Conversation")
for sender, message in st.session_state.chat_history:
    if sender == "You":
        st.markdown(f"<div style='text-align:right; color:#1E88E5;'><b>{sender}:</b> {message}</div>", unsafe_allow_html=True)
    else:
        st.markdown(f"<div style='text-align:left; color:#43A047;'><b>{sender}:</b> {message}</div>", unsafe_allow_html=True)

st.markdown("---")
st.markdown(
    "<p style='text-align:center;color:gray;'>Built with ❤️ using Streamlit and Transformers</p>",
    unsafe_allow_html=True
)
