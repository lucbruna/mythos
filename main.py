"""
╔══════════════════════════════════════════════════════════════╗
║            AI OFFLINE ASSISTANT - Main Entry Point           ║
╚══════════════════════════════════════════════════════════════╝

Launch the AI Offline Assistant with web UI or CLI interface.
"""

import os
import logging
logger = logging.getLogger(__name__)
import sys
import argparse
import threading

os.environ['PYTHONIOENCODING'] = 'utf-8'
try:
    sys.stdout.reconfigure(encoding='utf-8')
except Exception:
    logger.warning("except Exception suppressed", exc_info=True)

# Ensure we're in the right directory
os.chdir(os.path.dirname(os.path.abspath(__file__)))

from core import config
from llm.model_manager import manager as model_manager


def print_banner():
    """Print the application banner."""
    banner = """
    +==================================================+
    |   MYTHOS AI - 5 Agentes Especializados           |
    |   Codificador | Criador | Clonador               |
    |   Aprendiz | WebScraper                          |
    +==================================================+
    """
    try:
        print(banner)
    except UnicodeEncodeError:
        print("\n=== MYTHOS AI - 5 Agentes Especializados ===\n")


def check_dependencies():
    """Check if required dependencies are installed."""
    missing = []
    optional_missing = []
    required = ['fastapi', 'uvicorn', 'socketio', 'psutil']
    optional = ['llama_cpp', 'huggingface_hub', 'numpy']

    for pkg in required:
        try:
            __import__(pkg)
        except ImportError:
            missing.append(pkg)

    for pkg in optional:
        try:
            __import__(pkg)
        except ImportError:
            optional_missing.append(pkg)

    if missing:
        print(f"\n[Faltando] Dependencias obrigatorias: {', '.join(missing)}")
        print("   Instale com: pip install -r requirements.txt")
        return False

    if optional_missing:
        print(f"[Opcional] Faltando: {', '.join(optional_missing)}")
        print("   (opcional) pip install " + ' '.join(optional_missing))

    return True


def ensure_model():
    """Ensure at least one model is available."""
    downloaded = model_manager.list_downloaded()

    if not downloaded:
        print("\n[Download] Nenhum modelo encontrado. Opcoes disponiveis:\n")
        available = model_manager.list_available()
        for i, model in enumerate(available, 1):
            print(f"   {i}. {model['id']}")
            print(f"      {model['description']}")
            print(f"      Tamanho: ~{model['size_mb']} MB | Qualidade: {model['quality']}")
            print()

        print("   0. Sair")

        while True:
            try:
                choice = input("\n   Escolha um modelo para baixar (numero): ").strip()
                if choice == '0':
                    print("   Saindo...")
                    sys.exit(0)
                idx = int(choice) - 1
                if 0 <= idx < len(available):
                    model_id = available[idx]['id']
                    print(f"\n[Download] Baixando {model_id}... Isso pode levar alguns minutos.\n")
                    success, result = model_manager.download_model(model_id)
                    if success:
                        print(f"[OK] Modelo baixado: {result}")
                        return result
                    else:
                        print(f"[ERRO] {result}")
                        return None
                else:
                    print("   Opcao invalida.")
            except (ValueError, EOFError):
                print("   Entrada invalida.")
                continue
    else:
        print(f"\n[OK] {len(downloaded)} modelo(s) disponivel(is):")
        for m in downloaded:
            print(f"   * {m['id']} ({m['size_mb']} MB) - {m['description']}")

    return model_manager.get_default_model()


def start_web_ui(model_path=None):
    """Start the web UI server with FastAPI + uvicorn."""
    print("\n[WEB] Carregando servidor... (pode levar ~20s na primeira vez)")
    import time
    t = time.time()
    from web.app import agent, start_server, init_agent
    init_agent()
    print(f"[WEB] Servidor carregado em {time.time()-t:.1f}s")

    print(f"[WEB] Iniciando FastAPI em http://localhost:{config.PORT}")
    print(f"   Pressione Ctrl+C para parar\n")

    # Check if local LLM is available
    try:
        import llama_cpp
        has_llama = True
    except ImportError:
        has_llama = False

    if model_path and has_llama:
        def load_in_background():
            agent.load_model(model_path)
        threading.Thread(target=load_in_background, daemon=True).start()
        print(f"   Modelo: {os.path.basename(model_path)}")
    else:
        agent.tools_mode = True
        print("   [INFO] llama-cpp-python nao instalado. Modo Ferramentas ativado.")
        print("   Sistema funcionara com multi-agente + tools (sem LLM local).")
        print("   Para usar LLM local, instale: pip install llama-cpp-python")

    start_server(open_browser=True)


def start_cli(model_path=None):
    """Start the CLI interface."""
    from llm.engine import AIAgent

    agent = AIAgent()

    if model_path:
        print(f"\n[CLI] Carregando modelo: {os.path.basename(model_path)}...")
        if not agent.load_model(model_path):
            print("[ERRO] Falha ao carregar modelo.")
            return

    print("\n[CLI] Digite 'sair' para encerrar, 'limpar' para nova conversa\n")

    while True:
        try:
            user_input = input("Voce: ").strip()
            if not user_input:
                continue
            if user_input.lower() in ('sair', 'exit', 'quit'):
                print("\nAte logo!")
                break
            if user_input.lower() in ('limpar', 'clear'):
                agent.clear_conversation()
                print("[OK] Conversa limpa.\n")
                continue

            print("\nIA Assistente:", end=" ", flush=True)
            response = agent.process_message(user_input)
            print(response)
            print()

        except KeyboardInterrupt:
            print("\n\nAte logo!")
            break
        except EOFError:
            break


def main():
    parser = argparse.ArgumentParser(
        description='🤖 AI Offline Assistant - IA local e poderosa'
    )
    parser.add_argument('--web', action='store_true', default=True,
                        help='Iniciar com interface web (padrão)')
    parser.add_argument('--cli', action='store_true',
                        help='Iniciar em modo CLI')
    parser.add_argument('--model', type=str,
                        help='Caminho para o modelo GGUF')
    parser.add_argument('--no-browser', action='store_true',
                        help='Não abrir navegador automaticamente')
    parser.add_argument('--port', type=int, default=config.PORT,
                        help=f'Porta do servidor web (padrão: {config.PORT})')

    args = parser.parse_args()

    print_banner()

    if args.port:
        config.PORT = args.port

    # Check dependencies
    if not check_dependencies():
        sys.exit(1)

    # Ensure model is available
    model_path = args.model or ensure_model()

    # Start in requested mode
    if args.cli:
        start_cli(model_path)
    else:
        config.HOST = "0.0.0.0"
        start_web_ui(model_path)


if __name__ == '__main__':
    main()
