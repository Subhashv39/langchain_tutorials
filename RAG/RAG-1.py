from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings,OpenAI
import os
from dotenv import load_dotenv
from langchain_pinecone import PineconeVectorStore
from langchain.chat_models import init_chat_model
from langchain_core.prompts import ChatPromptTemplate
from openai import api_key

load_dotenv()

#Step - 1 (Loading file or input internal data)
# It will create the objects for the documents and each document object have page content and metadata
# loader = PyPDFLoader("../Data/offer letter.pdf")
# document = loader.load()
# print(f"Total Document objects created = {len(document)}")
#
# #Step - 2 (Splitting each document objects into chunks)
# #Now we are going to split the each document into chunks so we dont need to provide the whole context in single vector
# splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=100, add_start_index=True)
# chunks = splitter.split_documents(document)
# print(f"Total Chunks created = {len(chunks)}")
#
# #Step - 3 (Triggering Embedding model to turn chunks into vectors)
# #Now we are calling embedding model so it will chunk into numeric format which model can easily understand and predict
# embeddings = OpenAIEmbeddings(model="text-embedding-ada-002")
#
#
# #step - 4 (Storing the data into the vectordatabase)
# index_name = "rag-practice"
#
# store = PineconeVectorStore.from_documents(documents=chunks,
#                                            embedding=embeddings,
#                                            index_name=index_name,
#                                            pinecone_api_key=os.getenv("PINECONE_API_KEY"))

#Basic similarity Search
embeddings = OpenAIEmbeddings(model="text-embedding-ada-002")
query_store = PineconeVectorStore(embedding=embeddings, index_name="rag-practice")
query = "What is notice period"

result = query_store.similarity_search_with_score(query=query, k=3)
chunk_context = ""
for doc,score in result:
    chunk_context = chunk_context + doc.page_content
    # print(f"score: {score}")
    # print(f"content: {doc.page_content}")
    # printgit(f"metadata: {doc.metadata}")

#step - 5 Invoking the LLM to generate the output

system_message = "Please use these chunk context and answer the user query :"+chunk_context
model = init_chat_model(model="gpt-5-mini")
template = ChatPromptTemplate.from_messages([
    ("system",system_message),
    ("user",query)
])

#invoking chain
chain = template | model
final_result = chain.invoke({})
print(final_result)