import streamlit as st
import os
from dotenv import load_dotenv
import nest_asyncio

# Apply the patch to allow nested event loops
nest_asyncio.apply()

# --- Core LangChain Imports ---
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.memory import ConversationBufferMemory
from langchain.chains import ConversationalRetrievalChain, LLMChain
from langchain.prompts import PromptTemplate

# --- Document Loaders ---
from langchain_community.document_loaders import PyPDFLoader, TextLoader

# --- Vector Stores and Embeddings ---
from langchain_community.vectorstores import FAISS
from langchain_google_genai import GoogleGenerativeAIEmbeddings

# --- LLM Integrations ---
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_openai import ChatOpenAI
from langchain_groq import ChatGroq

# --- Tool Integration ---
from langchain_community.tools.tavily_search import TavilySearchResults

# --- 1. Main App Setup ---
st.set_page_config(page_title="Advanced RAG Chatbot", layout="wide")
st.title("🧠 Advanced RAG Chatbot: Chat with Docs & the Web")

# --- 2. Session State Initialization ---
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "qa_chain" not in st.session_state:
    st.session_state.qa_chain = None
if "processed_files" not in st.session_state:
    st.session_state.processed_files = []
if "llm" not in st.session_state:
    st.session_state.llm = None
if "api_key_status" not in st.session_state:
    st.session_state.api_key_status = "Using default: Gemini Flash"
if "intent_chain" not in st.session_state:
    st.session_state.intent_chain = None
if "current_model_name" not in st.session_state:
    st.session_state.current_model_name = "Google Gemini (gemini-1.5-flash-latest)"
if "pending_llm" not in st.session_state:
    st.session_state.pending_llm = None
if "pending_model_name" not in st.session_state:
    st.session_state.pending_model_name = None


# --- 3. Backend Functions ---

@st.cache_resource(show_spinner="Processing documents...")
def process_documents(uploaded_files, _embeddings_model):
    """
    Loads, splits, and embeds the text from multiple uploaded documents.
    Returns a unified vector store for all documents.
    """
    all_chunks = []
    temp_dir = "./temp_files"
    if not os.path.exists(temp_dir):
        os.makedirs(temp_dir)

    for file in uploaded_files:
        temp_file_path = os.path.join(temp_dir, file.name)
        with open(temp_file_path, "wb") as f:
            f.write(file.getvalue())

        file_extension = os.path.splitext(file.name)[1]
        if file_extension == ".pdf":
            loader = PyPDFLoader(temp_file_path)
        elif file_extension == ".txt":
            loader = TextLoader(temp_file_path)
        else:
            st.warning(f"Unsupported file type: {file.name}. Skipping.")
            continue
        
        documents = loader.load()
        
        # --- FIX: Clean text to remove problematic characters ---
        for doc in documents:
            doc.page_content = doc.page_content.encode('utf-8', 'ignore').decode('utf-8')

        text_splitter = RecursiveCharacterTextSplitter(chunk_size=1500, chunk_overlap=300)
        chunks = text_splitter.split_documents(documents)
        all_chunks.extend(chunks)

    if not all_chunks:
        return None

    vectorstore = FAISS.from_documents(documents=all_chunks, embedding=_embeddings_model)
    return vectorstore

def get_llm_and_name(provider, api_key=None):
    """Initializes and returns the selected LLM and its display name."""
    if provider == "OpenAI":
        llm = ChatOpenAI(api_key=api_key, model_name="gpt-4o", temperature=0.2)
        return llm, f"OpenAI ({llm.model_name})"
    elif provider == "Groq":
        llm = ChatGroq(api_key=api_key, model_name="llama3-70b-8192", temperature=0.2)
        return llm, f"Groq ({llm.model_name})"
    else: # Default to Google Gemini
        llm = ChatGoogleGenerativeAI(model="gemini-1.5-flash-latest", temperature=0.2)
        return llm, f"Google Gemini ({llm.model})"

def validate_api_key(provider, api_key):
    """Validates the API key by making a simple test call."""
    if not api_key:
        st.error(f"Please enter the API Key for {provider}.")
        return False
    try:
        if provider == "OpenAI":
            test_llm = ChatOpenAI(api_key=api_key, model_name="gpt-3.5-turbo")
            test_llm.invoke("Hi")
        elif provider == "Groq":
            test_llm = ChatGroq(api_key=api_key, model_name="llama3-8b-8192")
            test_llm.invoke("Hi")
        elif provider == "Google Gemini":
             test_llm = ChatGoogleGenerativeAI(model="gemini-1.5-flash-latest", google_api_key=api_key)
             test_llm.invoke("Hi")
        return True
    except Exception as e:
        st.error(f"Invalid API Key for {provider}. Please check the key and try again.")
        return False

# --- 4. Sidebar / Control Panel ---
with st.sidebar:
    st.header("Controls")
    
    uploaded_files = st.file_uploader(
        "Upload your documents",
        type=["pdf", "txt"],
        accept_multiple_files=True,
        help="Upload one or more PDF or TXT files to create a knowledge base."
    )

    if uploaded_files:
        if st.button("Process Documents"):
            load_dotenv()
            google_api_key = os.getenv("GOOGLE_API_KEY")
            if not google_api_key:
                st.error("GOOGLE_API_KEY not found in .env file. This is required for embeddings.")
            else:
                embeddings = GoogleGenerativeAIEmbeddings(model="models/embedding-001", google_api_key=google_api_key)
                vectorstore = process_documents(uploaded_files, embeddings)
                
                if vectorstore:
                    if st.session_state.llm is None:
                        st.session_state.llm, st.session_state.current_model_name = get_llm_and_name("Google Gemini")

                    intent_template = """Classify the user's input as "question" or "conversational". Input: {user_input} Classification:"""
                    intent_prompt = PromptTemplate.from_template(intent_template)
                    st.session_state.intent_chain = LLMChain(llm=st.session_state.llm, prompt=intent_prompt)

                    no_match_response_text = "I don't have enough information in the documents to answer that."
                    prompt_template = f"""You are a helpful assistant. Use the context to answer the question. If you don't know, say "{no_match_response_text}" Context: {{context}} Chat History: {{chat_history}} Question: {{question}} Answer:"""
                    qa_prompt = PromptTemplate.from_template(prompt_template)
                    
                    memory = ConversationBufferMemory(memory_key="chat_history", return_messages=True, output_key="answer")
                    
                    retriever = vectorstore.as_retriever(search_type="mmr", search_kwargs={'k': 8})

                    st.session_state.qa_chain = ConversationalRetrievalChain.from_llm(
                        llm=st.session_state.llm,
                        retriever=retriever,
                        memory=memory,
                        combine_docs_chain_kwargs={"prompt": qa_prompt}
                    )
                    st.session_state.processed_files = [file.name for file in uploaded_files]
                    st.session_state.chat_history = []
                    st.success("Documents processed! Ready to chat.")
                else:
                    st.error("No valid documents to process.")

    with st.expander("⚙️ Configure Model & API Keys"):
        st.info(st.session_state.api_key_status)
        
        provider = st.selectbox("Choose AI Provider", ["Google Gemini", "OpenAI", "Groq"])
        api_key_input = st.text_input(f"Enter {provider} API Key", type="password", key=f"{provider}_api_key")

        if st.button("Validate Key"):
            if validate_api_key(provider, api_key_input):
                st.session_state.pending_llm, st.session_state.pending_model_name = get_llm_and_name(provider, api_key_input)
                st.success("Key is valid. Press 'Confirm' to switch model.")
            else:
                st.session_state.api_key_status = f"Invalid Key for {provider}"

        if st.session_state.pending_llm:
            st.warning("Confirming will reset your current chat history.")
            col1, col2 = st.columns(2)
            with col1:
                if st.button("Confirm & Reset Chat", type="primary"):
                    st.session_state.llm = st.session_state.pending_llm
                    st.session_state.current_model_name = st.session_state.pending_model_name
                    st.session_state.api_key_status = f"Validated: Using {st.session_state.current_model_name}"
                    
                    if st.session_state.qa_chain:
                        # Correctly update the LLM on the internal component chains
                        st.session_state.qa_chain.combine_docs_chain.llm_chain.llm = st.session_state.llm
                        st.session_state.qa_chain.question_generator.llm = st.session_state.llm
                        st.session_state.intent_chain.llm = st.session_state.llm
                        st.info("Chatbot model updated.")

                    st.session_state.chat_history = [] # Clear chat history
                    st.session_state.pending_llm = None
                    st.session_state.pending_model_name = None
                    st.rerun()
            with col2:
                if st.button("Cancel"):
                    st.session_state.pending_llm = None
                    st.session_state.pending_model_name = None
                    st.rerun()

# --- 5. Main Chat Interface ---
if st.session_state.qa_chain:
    st.info(f"Chatting with: {', '.join(st.session_state.processed_files)}")
    
    for message in st.session_state.chat_history:
        with st.chat_message(message["role"]):
            st.write(message["content"])

    st.caption(f"Replying with: {st.session_state.current_model_name}")
    if prompt := st.chat_input("Ask a question about your documents..."):
        with st.chat_message("user"):
            st.write(prompt)
        st.session_state.chat_history.append({"role": "user", "content": prompt})

        try:
            with st.chat_message("assistant"):
                intent_result = st.session_state.intent_chain.invoke({"user_input": prompt})
                intent = intent_result['text'].strip().lower()

                if "conversational" in intent:
                    conversational_template = "You are a friendly chatbot. Respond to the user's input: {user_input}"
                    conversational_prompt = PromptTemplate.from_template(conversational_template)
                    conversational_chain = LLMChain(llm=st.session_state.llm, prompt=conversational_prompt)
                    final_answer = conversational_chain.invoke({"user_input": prompt})['text']
                else:
                    with st.spinner("Searching documents..."):
                        rag_result = st.session_state.qa_chain.invoke({"question": prompt})
                        rag_answer = rag_result['answer'].strip()

                    if "I don't have enough information" in rag_answer:
                        with st.spinner("Couldn't find in docs, searching online..."):
                            load_dotenv()
                            if not os.getenv("TAVILY_API_KEY"):
                                st.error("TAVILY_API_KEY not found. Web search is disabled.")
                                final_answer = "I couldn't find an answer in the documents, and I'm unable to search online without a Tavily API key."
                            else:
                                search_tool = TavilySearchResults()
                                search_results = search_tool.invoke({"query": prompt})
                                
                                summarization_template = "You are an expert summarizer. A user asked: \"{question}\"\nHere are the search results: {search_results}\nProvide a concise answer."
                                summarization_prompt = PromptTemplate.from_template(summarization_template)
                                summarization_chain = LLMChain(llm=st.session_state.llm, prompt=summarization_prompt)
                                summary = summarization_chain.invoke({"question": prompt, "search_results": search_results})['text']
                                final_answer = f"I couldn't find a definitive answer in your documents. Based on an internet search:\n\n{summary}"
                    else:
                        final_answer = rag_answer

                st.write(final_answer)
                st.session_state.chat_history.append({"role": "assistant", "content": final_answer})

        except Exception as e:
            st.error(f"An error occurred: {e}")

else:
    st.info("Please upload and process documents to start the chat.")
