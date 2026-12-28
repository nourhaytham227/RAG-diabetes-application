import dotenv
import os
from langchain_core.prompts import ChatPromptTemplate, SystemMessagePromptTemplate, HumanMessagePromptTemplate
from langchain_core.messages import SystemMessage, HumanMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from vector_db import query_collection_cosine, add_sources_to_collection
import os

dotenv.load_dotenv()



llm = ChatGoogleGenerativeAI(model='gemini-3.1-flash-lite', temperature=0.7, max_output_tokens=1024, api_key=os.getenv("GOOGLE_API_KEY"))

add_sources = input("Do you want to add sources to the collection? (yes/no): ")
if add_sources.lower() == "yes":
    add_sources_to_collection()

query = str(input("Enter your query: "))
Context = query_collection_cosine(query)

messages = [
    SystemMessage(content="You are a helpful assistant that provides information based on the provided context."+ Context),
    HumanMessage(content=query)
]
response = llm.invoke(messages)
print(response.content[0]['text'])
