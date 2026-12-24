
import os
import math
from pathlib import Path

import streamlit as st

from langchain_google_genai import (
    ChatGoogleGenerativeAI,
    GoogleGenerativeAIEmbeddings
)

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate


# ==================================
# 1. PAGE CONFIGURATION
# ==================================

st.set_page_config(
    page_title="College RAG Chatbot",
    page_icon="🎓",
    layout="centered"
)

st.title("🎓 College RAG Chatbot")
st.caption("Ask questions about your college")


# ==================================
# 2. LOAD RAG SYSTEM
# ==================================

@st.cache_resource
def load_rag_system():

    api_key = (
        st.secrets.get("GOOGLE_API_KEY", "")
        if "GOOGLE_API_KEY" in st.secrets
        else os.getenv("GOOGLE_API_KEY", "")
    )

    if not api_key:
        raise ValueError("GOOGLE_API_KEY is missing")

    os.environ["GOOGLE_API_KEY"] = api_key

    # Load document
    file_path = Path(__file__).parent / "college.txt"

    if not file_path.exists():
        raise FileNotFoundError("college.txt not found!")

    with open(file_path, "r", encoding="utf-8") as file:
        text = file.read()

    if not text.strip():
        raise ValueError("college.txt is empty!")

    docs = [
        Document(
            page_content=text,
            metadata={"source": "college.txt"}
        )
    ]

    # Split document
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=100
    )

    chunks = splitter.split_documents(docs)

    # Initialize embeddings
    embeddings = GoogleGenerativeAIEmbeddings(
        model="models/gemini-embedding-001"
    )

    # Create vectors
    chunk_texts = [
        doc.page_content for doc in chunks
    ]

    vectors = embeddings.embed_documents(chunk_texts)

    # Initialize Gemini LLM
    llm = ChatGoogleGenerativeAI(
        model="gemini-3.5-flash-lite",
        temperature=0
    )

    return chunks, vectors, embeddings, llm


# ==================================
# 3. RETRIEVE DOCUMENTS
# ==================================

def retrieve_documents(question, chunks, vectors, embeddings, k=3):

    query_vector = embeddings.embed_query(question)

    scores = []

    norm_a = math.sqrt(
        sum(a * a for a in query_vector)
    )

    for i, vector in enumerate(vectors):

        dot_product = sum(
            a * b for a, b in zip(query_vector, vector)
        )

        norm_b = math.sqrt(
            sum(b * b for b in vector)
        )

        similarity = (
            dot_product / (norm_a * norm_b)
            if norm_a and norm_b else 0
        )

        scores.append((similarity, chunks[i]))

    # Sort by similarity
    scores.sort(
        key=lambda x: x[0],
        reverse=True
    )

    return [
        doc for score, doc in scores[:k]
    ]


# ==================================
# 4. CREATE PROMPT
# ==================================

prompt = ChatPromptTemplate.from_template("""
You are a helpful college information assistant.

Answer the question using ONLY the provided context.

Rules:
1. Do not make up information.
2. If the answer is not available in the context,
   say:
   "Sorry, this information is not available
   in the college document."
3. Give clear and simple answers.
4. Use proper headings when necessary.
5. Use bullet points for lists.
6. Keep answers easy to understand.

Context:
{context}

Question:
{question}

Answer:
""")


# ==================================
# 5. CLEAN GEMINI RESPONSE
# ==================================

def clean_response(response):

    answer = response.content

    # Handle normal string response
    if isinstance(answer, str):
        return answer.strip()

    # Handle list-based Gemini response
    if isinstance(answer, list):

        text_parts = []

        for item in answer:

            if isinstance(item, str):
                text_parts.append(item)

            elif isinstance(item, dict):

                if item.get("type") == "text":
                    text_parts.append(
                        item.get("text", "")
                    )

        return "\n".join(
            part for part in text_parts if part
        ).strip()

    # Handle unexpected response format
    return str(answer)


# ==================================
# 6. ASK QUESTION
# ==================================

def ask_question(question, rag):

    chunks, vectors, embeddings, llm = rag

    # Retrieve relevant documents
    relevant_docs = retrieve_documents(
        question,
        chunks,
        vectors,
        embeddings
    )

    # Combine retrieved context
    context = "\n\n".join(
        doc.page_content
        for doc in relevant_docs
    )

    # Create chain
    chain = prompt | llm

    # Generate answer
    response = chain.invoke({
        "context": context,
        "question": question
    })

    # Return clean text only
    return clean_response(response)


# ==================================
# 7. LOAD CHATBOT
# ==================================

try:

    with st.spinner("Loading college knowledge base..."):

        rag = load_rag_system()

    st.success("College knowledge base loaded successfully!")

except Exception as e:

    st.error(f"Unable to load chatbot: {e}")
    st.stop()


# ==================================
# 8. CHAT HISTORY
# ==================================

if "messages" not in st.session_state:

    st.session_state.messages = []


# Clear chat button
if st.button("🗑️ Clear Chat"):

    st.session_state.messages = []
    st.rerun()


# Display previous messages
for message in st.session_state.messages:

    with st.chat_message(message["role"]):

        st.markdown(message["content"])


# ==================================
# 9. CHAT INPUT
# ==================================

question = st.chat_input(
    "Ask something about your college..."
)


# ==================================
# 10. GENERATE ANSWER
# ==================================

if question:

    # Display user question
    st.session_state.messages.append({
        "role": "user",
        "content": question
    })

    with st.chat_message("user"):

        st.markdown(question)

    # Generate chatbot response
    with st.chat_message("assistant"):

        with st.spinner("Searching college information..."):

            try:

                answer = ask_question(
                    question,
                    rag
                )

                # Display clean formatted answer
                st.markdown(answer)

                # Save answer in chat history
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": answer
                })

            except Exception as e:

                st.error(f"Error generating answer: {e}")
