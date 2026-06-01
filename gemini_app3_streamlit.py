# Gemini Chatbot Demo with Streamlit and LangChain

import streamlit as st
import time
from dotenv import load_dotenv
from langchain_core.prompts import ChatPromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.output_parsers import StrOutputParser

# Load environment variables
load_dotenv()

# Streamlit UI
st.title("LangChain Demo With Gemini")
input_text = st.text_input("Enter your question here")

# Create prompt template
prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a chatbot"),
    ("human", "Question:{question}")
])

# Output parser
output_parser = StrOutputParser()

# Sequential backup list of free-tier models to bypass 503 errors
free_models = ["gemini-3.5-flash", "gemini-2.5-flash", "gemini-1.5-flash", "gemini-2.5-pro"]

if input_text:
    response_generated = False
    
    # Visual progress indicator for user feedback
    with st.spinner("Processing request..."):
        for model_name in free_models:
            try:
                # Dynamic initialization using the active loop model
                llm = ChatGoogleGenerativeAI(
                    model=model_name,
                    temperature=0,
                    max_tokens=None,
                    timeout=None,
                    max_retries=1,  # Kept small to trigger fallback fast
                )
                
                # Reconstruct chain on the fresh model instance
                chain = prompt | llm | output_parser
                
                # Execute pipeline execution
                response = chain.invoke({'question': input_text})
                
                # Render final results to UI on success
                st.success(f"Generated successfully using model: `{model_name}`")
                st.write(response)
                
                response_generated = True
                break  # Successfully generated text, stop fallback loop
                
            except Exception as e:
                # Intercept 503 or overload scenarios natively
                if "503" in str(e) or "UNAVAILABLE" in str(e).upper():
                    st.warning(f"Model `{model_name}` is currently overloaded (503). Swapping to backup...")
                    time.sleep(1.5)  # Quick resting buffer before fallback initialization
                    continue
                else:
                    # Capture unhandled application logic faults safely
                    st.error(f"An unexpected error occurred with `{model_name}`: {e}")
                    break

        if not response_generated:
            st.error("All available free Gemini models are currently overloaded. Please wait a minute and try again.")
