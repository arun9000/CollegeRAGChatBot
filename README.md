🎓 College RAG Chatbot

An AI-powered College Information Chatbot built using Retrieval-Augmented Generation (RAG), Google Gemini, LangChain, and Streamlit.

This chatbot answers questions about college information using a text document (college.txt) as its knowledge source.

🚀 Features
Ask questions about college information.
Uses Google Gemini for AI-generated responses.
Uses Gemini Embeddings for semantic search.
Splits documents into smaller chunks.
Retrieves relevant information using cosine similarity.
Generates answers based only on retrieved context.
Interactive web-based chat interface using Streamlit.
Maintains chat history during the session.
🛠️ Technologies Used
Python
Streamlit
LangChain
Google Gemini API
Gemini Embeddings
Retrieval-Augmented Generation (RAG)
📁 Project Structure
text
CollegeRAGChatBot/
│
├── app.py
├── college.txt
├── requirements.txt
├── README.md
├── .gitignore
│
└── .streamlit/
    └── secrets.toml

⚙️ Installation and Setup
1. Clone the repository
bash
git clone https://github.com/arun9000/CollegeRAGChatBot.git

2. Navigate to the project directory
bash
cd CollegeRAGChatBot

3. Create a virtual environment
bash
python -m venv venv

4. Activate the virtual environment

Windows PowerShell:

powershell
.\venv\Scripts\Activate.ps1

5. Install dependencies
bash
pip install -r requirements.txt

6. Configure Google Gemini API Key

Create a .streamlit folder and a secrets.toml file inside it.

Add your API key:

toml
GOOGLE_API_KEY = "YOUR_GOOGLE_API_KEY"


Get your API key from Google AI Studio.

7. Run the application
bash
python -m streamlit run app.py


The application will open at:

http://localhost:8501

🔍 How It Works
Document Loading: Reads college information from college.txt.
Text Splitting: Splits the document into smaller chunks.
Embeddings: Converts text chunks into vector representations using Gemini Embeddings.
Similarity Search: Finds the most relevant chunks using cosine similarity.
Context Retrieval: Passes the retrieved information to Gemini.
Answer Generation: Gemini generates an answer based on the retrieved context.
🔐 Security
API keys are stored in Streamlit secrets.
Sensitive configuration files are excluded using .gitignore.
Never upload your actual API keys to GitHub.
👨‍💻 Author

Arun

GitHub: https://github.com/arun9000

⭐ If you find this project useful, feel free to explore and contribute!
