import streamlit as st
import time
from dotenv import load_dotenv
from langchain_core.prompts import ChatPromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.output_parsers import StrOutputParser

# Load environment variables
load_dotenv()

# Streamlit UI
st.title("🌍 Language Translation App - GEN AI")
st.write("Translate English text into Tamil or Sinhala using Gemini AI.")

# User input
input_text = st.text_area("Enter English text")

# Language selection
output_language = st.selectbox(
    "Select Output Language", ["Tamil", "Sinhala"]
)

# Prompt template
prompt = ChatPromptTemplate.from_messages([
    (
        "system", 
        "You are a helpful language translator. Translate the following text from {input_language} to {output_language}."
    ), 
    ("human", "{input}")
])

# Output parser
output_parser = StrOutputParser()

# Active, supported Gemini free-tier models (Older 1.5 versions are removed to avoid 404s)
free_models = [
    "gemini-3.5-flash",
    "gemini-3.1-flash-lite", 
    "gemini-3.0-flash",
    "gemini-2.5-flash"
]

# Translate button
if st.button("Translate"):
    if not input_text.strip():
        st.warning("Please enter some text.")
    else:
        response_generated = False
        with st.spinner("Translating..."):
            for model_name in free_models:
                try:
                    # Initialize model dynamically
                    llm = ChatGoogleGenerativeAI(
                        model=model_name,
                        temperature=0,
                        max_tokens=None,
                        timeout=None,
                        max_retries=1,
                    )
                    
                    # Create chain execution layer
                    chain = prompt | llm | output_parser
                    
                    # Generate translation
                    response = chain.invoke({
                        "input_language": "English",
                        "output_language": output_language,
                        "input": input_text
                    })
                    
                    # Display result to UI
                    st.success(f"Translated successfully using model: `{model_name}`")
                    st.subheader("Translated Output")
                    st.write(response)
                    
                    response_generated = True
                    break  # Success! Break out of the fallback model loop
                    
                except Exception as e:
                    err_msg = str(e).upper()
                    # Catch capacity issues (503), rate limits (429), or general unavailabilities
                    if "503" in err_msg or "UNAVAILABLE" in err_msg or "429" in err_msg:
                        st.warning(f"Model `{model_name}` is busy or rate-limited. Trying backup model...")
                        time.sleep(1.5)  # Quick rest cushion before triggering next network thread
                        continue
                    else:
                        # Capture alternative errors (like authentication or bad parameters) and stop execution
                        st.error(f"Error with `{model_name}`:\n{e}")
                        break

            if not response_generated:
                st.error("All Gemini free-tier models are currently busy or unavailable. Please try again later.")
