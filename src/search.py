import os

from dotenv import load_dotenv
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnableLambda, RunnablePassthrough
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_postgres import PGVector

load_dotenv()

PROMPT_TEMPLATE = """
CONTEXTO:
{contexto}

REGRAS:
- Responda somente com base no CONTEXTO.
- Se a informação não estiver explicitamente no CONTEXTO, responda:
  "Não tenho informações necessárias para responder sua pergunta."
- Nunca invente ou use conhecimento externo.
- Nunca produza opiniões ou interpretações além do que está escrito.

EXEMPLOS DE PERGUNTAS FORA DO CONTEXTO:
Pergunta: "Qual é a capital da França?"
Resposta: "Não tenho informações necessárias para responder sua pergunta."

Pergunta: "Quantos clientes temos em 2024?"
Resposta: "Não tenho informações necessárias para responder sua pergunta."

Pergunta: "Você acha isso bom ou ruim?"
Resposta: "Não tenho informações necessárias para responder sua pergunta."

PERGUNTA DO USUÁRIO:
{pergunta}

RESPONDA A "PERGUNTA DO USUÁRIO"
"""


def require_env(name):
    value = os.getenv(name)
    if not value:
        raise RuntimeError(f"Variável de ambiente {name} não definida. Confira o arquivo .env.")
    return value


def get_vector_store(pre_delete_collection=False):
    embeddings = GoogleGenerativeAIEmbeddings(
        model=require_env("GOOGLE_EMBEDDING_MODEL"),
        google_api_key=require_env("GOOGLE_API_KEY"),
        transport="rest",
    )
    return PGVector(
        embeddings=embeddings,
        collection_name=require_env("PG_VECTOR_COLLECTION_NAME"),
        connection=require_env("DATABASE_URL"),
        pre_delete_collection=pre_delete_collection,
    )


def build_context(store, question):
    results = store.similarity_search_with_score(question, k=10)
    if not results:
        raise RuntimeError("Banco vetorial vazio. Execute antes: python src/ingest.py")
    return "\n\n".join(document.page_content for document, _ in results)


def search_prompt(question=None):
    try:
        store = get_vector_store()
        llm = ChatGoogleGenerativeAI(
            model=require_env("GOOGLE_LLM_MODEL"),
            google_api_key=require_env("GOOGLE_API_KEY"),
            temperature=0,
            max_retries=2,
            transport="rest",
        )
    except Exception as error:
        print(f"Erro de inicialização: {error}")
        return None

    chain = (
        {
            "contexto": RunnableLambda(lambda text: build_context(store, text)),
            "pergunta": RunnablePassthrough(),
        }
        | PromptTemplate.from_template(PROMPT_TEMPLATE)
        | llm
        | StrOutputParser()
    )
    return chain.invoke(question) if question else chain
