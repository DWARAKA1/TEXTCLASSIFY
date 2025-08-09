import os
import streamlit as st
from huggingface_hub import InferenceClient
from dotenv import load_dotenv

load_dotenv()

# Initialize client
client = InferenceClient(provider="groq", api_key=os.environ["HUGGINGFACE_API_KEY"])

st.title("Text Classifier")

text_input = st.text_area("Enter text to classify:", height=100)

if st.button("Classify") and text_input:
    messages = [
        {"role": "system", "content": "Classify the sentiment of the following text as positive, negative, or neutral. Respond with only the classification."},
        {"role": "user", "content": text_input}
    ]
    
    with st.spinner("Classifying..."):
        completion = client.chat.completions.create(
            model="meta-llama/Llama-4-Scout-17B-16E-Instruct",
            messages=messages,
        )
        
    st.success(f"Classification: {completion.choices[0].message.content}")
