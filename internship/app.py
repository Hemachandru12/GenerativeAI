import streamlit as st
import os
import sys

st.set_page_config(page_title="Insurance Assistant", page_icon="🛡️", layout="wide")
st.title("🛡️ AI-Powered Insurance Assistant")

GROQ_API_KEY = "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"

try:
    from groq import Groq
    client = Groq(api_key=GROQ_API_KEY)
except ImportError:
    st.error("❌ Groq library not found. Run: pip install groq")
    st.stop()


def get_file_text(uploaded_file):
    """
    Extracts text based on file extension (PDF, DOCX, TXT).
    """
    file_extension = uploaded_file.name.split(".")[-1].lower()
    
    try:
        
        if file_extension == "pdf":
            from pypdf import PdfReader
            pdf_reader = PdfReader(uploaded_file)
            text = ""
            for page in pdf_reader.pages:
                text += page.extract_text()
            return text

        
        elif file_extension == "docx":
            import docx
            doc = docx.Document(uploaded_file)
            text = "\n".join([para.text for para in doc.paragraphs])
            return text

        
        elif file_extension == "txt":
            return uploaded_file.getvalue().decode("utf-8")
            
        else:
            return ""

    except ImportError as e:
        if "docx" in str(e) or file_extension == "docx":
            st.error("❌ Missing 'python-docx' library. Run: pip install python-docx")
        elif "pypdf" in str(e) or file_extension == "pdf":
            st.error("❌ Missing 'pypdf' library. Run: pip install pypdf")
        else:
            st.error(f"Error: {e}")
        st.stop()
    except Exception as e:
        st.error(f"Error reading file: {e}")
        return ""

@st.cache_resource(show_spinner="Processing Knowledge Base...")
def build_vector_store(text_content=None, is_uploaded=False):
    """
    Builds the RAG Vector Database. 
    NOTE: No Streamlit UI commands (st.write/st.toast) allowed inside here!
    """
    import pandas as pd
    from langchain_community.vectorstores import FAISS
    from langchain_huggingface import HuggingFaceEmbeddings
    from langchain_text_splitters import RecursiveCharacterTextSplitter
    from langchain_core.documents import Document

    
    if is_uploaded and text_content:
    
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200,
            separators=["\n\n", "\n", ".", " "]
        )
        texts = text_splitter.split_text(text_content)
        docs = [Document(page_content=t) for t in texts]
    else:
        default_knowledge_base = [
            "Policy Details: The Gold Plan is our premium offering. It covers 100% of all hospital expenses, including surgeries and private rooms.",
            "Policy Details: The Gold Plan also includes comprehensive dental coverage, paying for 80% of routine checkups, fillings, and major dental work.",
            "Policy Details: The Silver Plan is a budget-friendly option. It covers 80% of hospital expenses but requires a small co-pay for room charges.",
            "Policy Details: The Silver Plan does NOT include any dental coverage. Patients must pay for all dental procedures out-of-pocket.",
            "Claims Process: We have made filing a claim easy. Simply download the 'InsureFast' mobile app from the App Store or Google Play.",
            "Claims Process: Open the app, select 'File New Claim', and take clear photos of your hospital bills or accident damage.",
            "Claims Process: Our team reviews most claims within 24 to 48 hours. You will receive a notification via email once approved.",
            "Premium Info: Your monthly premium is determined by several factors, primarily your age, location, and driving history.",
            "Premium Info: We reward safe driving! If you have no accidents or traffic violations for 3 years, you qualify for a 10% 'Safe Driver' discount.",
            "Contact Info: If you need urgent assistance, our 24/7 helpline is available at 1-800-INSURE-ME or support@insurefast.com."
        ]
        docs = [Document(page_content=x) for x in default_knowledge_base]
        

    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    vector_db = FAISS.from_documents(docs, embeddings)
    
    return vector_db


def generate_response(prompt, context_text):
    """
    Sends the prompt + retrieved context to Groq (Llama 3.3).
    """
    try:
        chat_completion = client.chat.completions.create(
            messages=[
                {
                    "role": "system",
                    "content": "You are a professional and empathetic customer service representative for an insurance company. "
                               "Your goal is to provide clear, detailed, and helpful explanations based STRICTLY on the context provided. "
                               "Do not give one-word answers. Explain the steps or details fully in a polite tone. "
                               "If the answer is not in the context, say 'I cannot find that information in the provided document.'"
                },
                {
                    "role": "user",
                    "content": f"Context: {context_text}\n\nQuestion: {prompt}"
                }
            ],
            model="llama-3.3-70b-versatile", 
            temperature=0.7,
            max_tokens=500,
        )
        return chat_completion.choices[0].message.content
    except Exception as e:
        return f"⚠️ API Error: {e}"

with st.sidebar:
    st.header("📂 Upload Policy")
    st.write("Upload a PDF, Word Doc, or Text file.")
    
    uploaded_file = st.file_uploader("Choose a file", type=["pdf", "docx", "txt"])
    
    if uploaded_file:
        raw_text = get_file_text(uploaded_file)
        if raw_text:
            vector_db = build_vector_store(raw_text, is_uploaded=True)
            st.toast("✅ Document Analyzed Successfully!", icon="📂")
            st.success(f"Active Document: {uploaded_file.name}")
        else:
            st.error("Could not read text from the file.")
            vector_db = build_vector_store() 
    else:
        vector_db = build_vector_store()
        st.info("Using General Knowledge Base (Gold/Silver Plans)")

if "messages" not in st.session_state:
    st.session_state.messages = [{"role": "assistant", "content": "Hello! You can upload your policy (PDF, Word, or Text) or ask me general questions."}]

for msg in st.session_state.messages:
    st.chat_message(msg["role"]).write(msg["content"])

if user_input := st.chat_input("Ask a question..."):
    st.session_state.messages.append({"role": "user", "content": user_input})
    st.chat_message("user").write(user_input)

    retriever = vector_db.as_retriever(search_kwargs={"k": 3})
    relevant_docs = retriever.invoke(user_input)
    context_text = "\n".join([d.page_content for d in relevant_docs])

    with st.chat_message("assistant"):
        with st.spinner("Analyzing..."):
            response = generate_response(user_input, context_text)
            st.write(response)
            st.session_state.messages.append({"role": "assistant", "content": response})