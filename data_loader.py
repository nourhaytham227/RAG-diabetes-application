import os
from pathlib import Path
from dotenv import load_dotenv


load_dotenv()
def load_documents(docs_path):
    docs_path = Path(docs_path)
    sources= []
    for file_name in os.listdir(docs_path):
        if file_name.endswith(".txt"):
            file_path = os.path.join(docs_path, file_name)
            with open(file_path, "r") as f:
                text = f.read()
                sources.append({"source": file_name, "content": text})
            f.close()
    return sources

