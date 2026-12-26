# Ingestão e Busca Semântica com LangChain e Postgres

Lê um PDF, grava o conteúdo como vetores no PostgreSQL com pgVector e responde perguntas no terminal usando apenas o que está no documento.

## Pré-requisitos

- Python 3.11 a 3.13
- Docker com Docker Compose
- Chave de API do Gemini, criada em https://aistudio.google.com/apikey (a camada gratuita é suficiente)

## Como executar

1. Crie o ambiente virtual e instale as dependências:

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

2. Crie o arquivo `.env` e preencha `GOOGLE_API_KEY`:

```bash
cp .env.example .env
```

3. Suba o banco de dados:

```bash
docker compose up -d
```

4. Faça a ingestão do PDF:

```bash
python src/ingest.py
```

5. Inicie o chat:

```bash
python src/chat.py
```

Execute os comandos na raiz do projeto. Para encerrar o chat, digite `sair`.

## Exemplo

```
PERGUNTA: Qual o faturamento da Empresa SuperTechIABrazil?
RESPOSTA: R$ 10.000.000,00

PERGUNTA: Quantos clientes temos em 2024?
RESPOSTA: Não tenho informações necessárias para responder sua pergunta.
```

## Variáveis de ambiente

| Variável | Uso |
|---|---|
| `GOOGLE_API_KEY` | Chave da API do Gemini |
| `GOOGLE_EMBEDDING_MODEL` | Modelo de embeddings |
| `GOOGLE_LLM_MODEL` | Modelo que escreve a resposta |
| `DATABASE_URL` | Conexão com o PostgreSQL |
| `PG_VECTOR_COLLECTION_NAME` | Nome da collection no pgVector |
| `PDF_PATH` | Caminho do PDF |
| `POSTGRES_PORT` | Porta do banco na máquina local |

Se a porta 5432 já estiver em uso, altere `POSTGRES_PORT` e a porta em `DATABASE_URL`.

## Decisões técnicas

- **Modelos:** `gemini-embedding-001` e `gemini-3.5-flash-lite`, opções leves e com camada gratuita, suficientes para este volume.
- **Chunks:** 1000 caracteres com overlap de 150, conforme o enunciado.
- **Ingestão em lotes de 20:** a camada gratuita aceita 30 mil tokens de embeddings por minuto, e o PDF completo passa disso. Quando a cota acaba, o script espera 30 segundos e repete apenas o lote que falhou.
- **Reingestão:** cada execução apaga a collection e grava tudo de novo. Isso evita duplicar chunks e permite trocar o modelo de embeddings.
- **Temperatura 0:** reduz a variação das respostas.
