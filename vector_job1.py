# build_intro_db.py
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import TextLoader
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2",
    model_kwargs={'device': 'cpu'}
)

loader = TextLoader("/home/cngone1/tele/data/회사소개서.txt", encoding='utf-8')  # 파일명 맞게 수정
docs   = loader.load()

splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
chunks   = splitter.split_documents(docs)

Chroma.from_documents(chunks, embeddings, persist_directory="./vector_intro")
print("vector_intro DB 생성 완료!")
