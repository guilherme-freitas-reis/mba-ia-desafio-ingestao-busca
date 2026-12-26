import os

from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from tenacity import retry, retry_if_exception, stop_after_attempt, wait_fixed

from search import get_vector_store

load_dotenv()

PDF_PATH = os.getenv("PDF_PATH", "document.pdf")
BATCH_SIZE = 20


@retry(
    retry=retry_if_exception(lambda error: "429" in str(error)),
    wait=wait_fixed(30),
    stop=stop_after_attempt(5),
    before_sleep=lambda _: print("Cota de embeddings atingida. Nova tentativa em 30 s."),
    reraise=True,
)
def add_batch(store, batch):
    store.add_documents(batch)


def ingest_pdf():
    pages = PyPDFLoader(PDF_PATH).load()
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150)
    chunks = splitter.split_documents(pages)
    if not chunks:
        raise RuntimeError(f"Nenhum texto encontrado em {PDF_PATH}.")

    store = get_vector_store(pre_delete_collection=True)
    for start in range(0, len(chunks), BATCH_SIZE):
        batch = chunks[start : start + BATCH_SIZE]
        add_batch(store, batch)
        print(f"{start + len(batch)}/{len(chunks)} chunks gravados.")
    print(f"Ingestão concluída: {len(pages)} páginas, {len(chunks)} chunks.")


if __name__ == "__main__":
    ingest_pdf()
