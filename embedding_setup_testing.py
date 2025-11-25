from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_community.document_loaders.text import TextLoader
import langchain_core.document_loaders

from dotenv import load_dotenv
import os
from langchain_text_splitters import CharacterTextSplitter
load_dotenv()

embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")



# print("Embedding created successfully.", embedding_list, len(embedding_list[0]), "dimensions.")


current_directory = os.path.dirname(os.path.abspath(__file__))
file_path = os.path.join(current_directory,"books","odyssey.txt")




# The error UnicodeDecodeError: 'charmap' codec can't decode byte 0x9d in position 1532 occurs because the TextLoader by default attempts to open your file using the operating system's default encoding (often cp1252 on Windows), but your file (odyssey.txt) contains characters that are not compatible with that encoding (likely standard UTF-8 characters like smart quotes or em dashes).
# You need to explicitly tell the TextLoader to open the file using UTF-8 encoding, which is the standard for most modern text files.
# Solution
# Modify the TextLoader initialization in your code to specify encoding="utf-8":

loader = TextLoader(file_path, encoding='utf8')   # based on reason above we need to add utf-8 encoding type for the document to load
documents = loader.load()
docs_to_embed = list(documents[0].page_content[:500])
print("First 500 characters:", documents[0].page_content[:500])


# print("\n----------------------FULL DOCUMENT CONTENT-----------------------\n")

# for doc in documents:
#     print("Page Content:")
#     print(doc.page_content)
#     print("\nMetadata:")
#     print(doc.metadata)


embedding_list=embeddings.embed_documents(docs_to_embed)
print("Embedding created successfully.", embedding_list, len(embedding_list[0]), "dimensions.")