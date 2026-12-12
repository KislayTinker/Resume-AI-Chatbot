import glob
import os
from langchain_community.document_loaders import PyPDFLoader

def load_all_documents(folder="data"):
    docs = []
    for path in sorted(glob.glob(os.path.join(folder, "*.pdf"))):
        loaded = PyPDFLoader(path).load()
        for d in loaded:
            d.metadata["source_file"] = os.path.basename(path)
        docs.extend(loaded)
    return docs