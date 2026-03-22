from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_ollama import ChatOllama
import streamlit as st
import os

from dotenv import load_dotenv

load_dotenv()

#setting up our env variables for langchain tracking
os.environ['LANGCHAIN_API_KEY'] = os.getenv('LANGCHAIN_API_KEY')
os.environ['LANGCHAIN_TRACING_V2'] = "true"
os.environ['LANGCHAIN_PROJECT'] = "Q&A Chatbot with Ollama"

# Prompt Template
prompt = ChatPromptTemplate.from_messages(
    [
        ("system","You are a helpful assistant, shutup and answer the goddamn questions"),
        ("user","Question: {question}")
    ]
)

#function to generate response from the llm using langchain
def generate_response(question, llm, temperature, max_tokens):

    llm = ChatOllama(model= llm, temperature=temperature, max_tokens=max_tokens)
    output_parser = StrOutputParser()
    chain= prompt|llm|output_parser

    answer = chain.invoke({'question': question})

    return answer

#designing the app

#title
st.title("Enhanced Q&A chatbot with OpenAI")

#sidebar for settings
st.sidebar.title("Settings")

# Dropdown to select various openai models
llm = st.sidebar.selectbox("Select an OpenAI model",["qwen3:4b"])

# Adjust the response parameter called temperature
temperature = st.sidebar.slider("Temperature",min_value=0.0, max_value=1.0, value=0.7)
max_tokens = st.sidebar.slider("Max Tokens", min_value = 50, max_value=300, value=150)

# Main interface for user input
st.write("Go ahead and ask question")
user_input = st.text_input("You:")

if user_input:
    response = generate_response(user_input, llm, temperature, max_tokens)
    st.write(response)
else:
    st.write("Please provide the query")