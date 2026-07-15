from langchain_community.document_loaders import DirectoryLoader, PyPDFLoader, Docx2txtLoader, TextLoader, JSONLoader

class MainLoader:
    def __init__(self, path = "data"):
        self.documents = []
        self.path = path

    def allfileloader(self):
        self.documents += DirectoryLoader(self.path, glob = "**/*.pdf", loader_cls = PyPDFLoader).load()
        print("PDF Documents Loaded Sucessfully!")
        self.documents += DirectoryLoader(self.path, glob = "**/*.docx", loader_cls = Docx2txtLoader).load()
        print("Docx Documents Loaded Sucessfully!")
        self.documents += DirectoryLoader(self.path, glob = "**/*.txt", loader_cls = TextLoader, loader_kwargs = {"encoding":"utf-8"}).load()
        print("Text documents Loaded Sucessfully!")
        self.documents += DirectoryLoader(self.path, glob = "**/*.json", loader_cls = JSONLoader, loader_kwargs = {"jq_schema":".", "text_content":False}).load()
        print("Json Loaded sucessfully!")

        print("All Documents Loaded Sucessfully!")
        print(f"Documents Loaded: {len(self.documents)}")

        return self.documents