from search import search_prompt


def main():
    chain = search_prompt()

    if not chain:
        print("Não foi possível iniciar o chat. Verifique os erros de inicialização.")
        return

    print("Faça sua pergunta (digite 'sair' para encerrar):")
    while True:
        try:
            question = input("\nPERGUNTA: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if question.lower() == "sair":
            break
        if not question:
            continue
        try:
            print(f"RESPOSTA: {chain.invoke(question)}")
        except Exception as error:
            print(f"Erro ao consultar: {error}")


if __name__ == "__main__":
    main()
