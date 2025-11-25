from dotenv import load_dotenv
import os
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_community.document_loaders import TextLoader,CSVLoader
from langchain_community.vectorstores import Chroma
# from langchain_chroma import Chroma
from langchain_text_splitters import CharacterTextSplitter
from langchain_core.runnables import Runnable, RunnableLambda, RunnableSequence, RunnableConfig, RunnableParallel, RunnableBranch
from langchain_google_genai import GoogleGenerativeAIEmbeddings
import time
load_dotenv()


#embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")
#model = ChatGoogleGenerativeAI(model="gemini-2.5-flash-lite")

current_directory = os.path.dirname(os.path.abspath(__file__))
print("Current Dir= ", current_directory)
file_path = os.path.join(current_directory,"books","odyssey.txt")
print("File Path= ", file_path)
persistent_directory = os.path.join(current_directory, "db","chroma_db")

if not os.path.exists(persistent_directory):
    print("Chroma DB does not exists at Initializing new DB")
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"The file {file_path} does not exist.")

    loader = TextLoader(file_path, encoding='utf8')
    documents = loader.load()

    text_splitter = CharacterTextSplitter(chunk_size=1000, chunk_overlap=0)
    docs = text_splitter.split_documents(documents)

    print("\n -------------document Chunk Information------------------")
    print(f"Number of document chunks: {len(docs)}")
    print(f"Sample chunk:\n {docs[0].page_content}\n")

    print("\n -------------- Create Embeddings--------------------")
    embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")
   
    print("\n ------------- Finished Creating Embeddings-----------------")

    print("\n -------------- Create Vector Store--------------------")
    db = Chroma.from_documents(docs, persist_directory=persistent_directory)
    print("\n ------------- Finished Creating Vector Store-----------------")
else:
    print("Chroma DB exists at Loading existing DB. No need to initialize new DB")


