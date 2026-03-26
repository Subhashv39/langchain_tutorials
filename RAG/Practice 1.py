from langchain_community.document_loaders import PyPDFLoader, WebBaseLoader
from langchain_openai import OpenAIEmbeddings
from langchain_text_splitters  import RecursiveCharacterTextSplitter
from dotenv import load_dotenv
from pinecone import Pinecone, ServerlessSpec
import os
import bs4

load_dotenv()
# loader = PyPDFLoader("../Data/offer letter.pdf")
# web_loader = WebBaseLoader(web_paths=["https://docs.langchain.com/oss/python/integrations/chat"])
# docs = web_loader.load()
# documents = loader.load()
# print(len(docs))
# print(f"page_content = {docs[0].page_content[:500]}")
# print(f"metadata = {docs[0].metadata}")
# #print(f"author = {docs[0].metadata.get("author")}")
# text_splitter = RecursiveCharacterTextSplitter(chunk_size=10, chunk_overlap=2, add_start_index=True)
# chunks = text_splitter.split_documents(docs)
embedding_model = OpenAIEmbeddings(model="text-embedding-ada-002")
query = "What is python"
vector = embedding_model.embed_query(query)

#Connect the PineCone database to the project
pc = Pinecone(api_key=os.getenv("PINECONE_API_KEY"))
print(f"vector type: {type(vector)}")
print(f"vector length: {len(vector)}")
print(f"vector values: {vector[:5]}")
#print(len(chunks))
#creating index in pinecone/ Index means table
index_name ="rag-practice"
if index_name not in pc.list_indexes():
    pc.create_index(name=index_name,
                    dimension=1536,
                    metric="cosine",
                    spec= ServerlessSpec(cloud="aws", region="us-east-1")
                    )
    print(f"Index {index_name} created")

#Routing code to our index table
index = pc.Index(index_name)
print(f"index stat:{index.describe_index_stats()}")