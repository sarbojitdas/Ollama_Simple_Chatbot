import streamlit as st
from langchain_ollama import OllamaLLM
from langchain_core.prompts import ChatPromptTemplate
import os

st.set_page_config(page_title="Fast Ollama Chatbot", layout="centered")

## Prompt
prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a helpful assistant. Give detailed answers."),
    ("user", "{question}")
])

## Load model ONCE (🔥 HUGE SPEED BOOST)
@st.cache_resource
def load_llm(model, temperature, max_tokens):
    return OllamaLLM(
        model=model,
        temperature=temperature,
        num_predict=max_tokens,
        stream=True  # 🔥 enables streaming
    )

st.title("⚡ Fast Q&A Chatbot (Ollama)")

model = st.sidebar.selectbox(
    "Select Model",
    ["phi3:mini", "gemma:2b", "llama3.2:3b"]
)

temperature = st.sidebar.slider("Temperature", 0.0, 1.0, 0.5)
max_tokens = st.sidebar.slider("Max Tokens", 256, 2048, 1024)

llm = load_llm(model, temperature, max_tokens)

user_input = st.text_input("Ask your question:")

if user_input:
    response_container = st.empty()
    full_response = ""

    for chunk in llm.stream(prompt.format(question=user_input)):
        full_response += chunk
        response_container.markdown(full_response)

else:
    st.write("Enter a question to get started.")
