import streamlit as st
import openai
from langchain_openai import ChatOpenAI
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
import os
from dotenv import load_dotenv

load_dotenv()

#setting up our env variables
os.environ['LANGCHAIN_API_KEY'] = os.getenv('LANGCHAIN_API_KEY')
os.environ['LANGCHAIN_TRACING_V2'] = "true"
os.environ['LANGCHAIN_PROJECT'] = "Q&A Chatbot with OpenAI"
openai_apikey = os.getenv('OPENAI_API_KEY')

# Prompt Template
prompt = ChatPromptTemplate.from_messages(
    [
        ("system","You are a helpful assistant. Please respond to the user queries"),
        ("user","Question:{question}")
    ]
)

#function to generate response from the llm using langchain
def generate_response(question, api_key, llm, temperature, max_tokens):
    if api_key:
        openai.api_key = api_key

    llm = ChatOpenAI(model= llm)
    output_parser = StrOutputParser()
    chain= prompt|llm|output_parser

    answer = chain.invoke({'question': question})

    return answer

#designing the app

#title
st.title("Enhanced Q&A chatbot with OpenAI")

#sidebar for settings
st.sidebar.title("Settings")

#here, even if we dont enter, there will be default one loaded from the .env file
api_key = st.sidebar.text_input("Enter your OpenAI api key if any", openai_apikey,type="password")

# Dropdown to select various openai models
llm = st.sidebar.selectbox("Select an OpenAI model",["gpt-4o","gpt-4-turbo","gpt-4"])

# Adjust the response parameter called temperature
temperature = st.sidebar.slider("Temperature",min_value=0.0, max_value=1.0, value=0.7)
max_tokens = st.sidebar.slider("Max Tokens", min_value = 50, max_value=300, value=150)

# Main interface for user input
st.write("Go ahead and ask question")
user_input = st.text_input("You:")

if user_input:
    response = generate_response(user_input, api_key, llm, temperature, max_tokens)
    st.write(response)
else:
    st.write("Please provide the query")