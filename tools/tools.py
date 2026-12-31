"""
╔══════════════════════════════════════════════════════════════╗
║                    TOOLS REGISTRY                           ║
╚══════════════════════════════════════════════════════════════╝

All MYTHOS tools loaded at startup, registered in TOOLS dict.
"""

import json
import os
import re
import time
import subprocess
import datetime
import requests
import logging
import urllib.request
from typing import Optional, Any
from core.personal_profile import profile as user_profile
from core.sandbox_manager import sandbox_manager
from core.image_generator import image_generator
from core.online_manager import online
from tools.photo_editor import photo_editor
# Lazy import: speech_synthesizer importado sob demanda em voice_speak()

logger = logging.getLogger("tools")

execution_logs = {}


def run_sandboxed_code(code: str, timeout: int = 30) -> dict:
    """Executa codigo Python em ambiente isolado (sandbox) e retorna resultado."""
    result = sandbox_manager.execute(code, timeout=timeout)
    return {
        "output": result.get("output", ""),
        "error": result.get("error", ""),
        "success": not result.get("error"),
    }


TOOL_1 = {
    "name": "run_python",
    "description": "Executa codigo Python em ambiente sandbox isolado (Fable 5 Code-as-Action). Parametro 'code' e obrigatorio.",
    "parameters": {
        "type": "object",
        "properties": {
            "code": {"type": "string", "description": "Codigo Python a executar"}
        },
        "required": ["code"],
    },
}


def run_python_action(code: str) -> str:
    result = run_sandboxed_code(code)
    if result["error"]:
        return f"Erro: {result['error']}"
    return result["output"] or "(sem saida)"


TOOL_2 = {
    "name": "gerar_imagem",
    "description": "Gera uma imagem usando IA generativa (Fable 5). Parametro 'prompt' e obrigatorio.",
    "parameters": {
        "type": "object",
        "properties": {
            "prompt": {"type": "string", "description": "Descricao da imagem desejada"}
        },
        "required": ["prompt"],
    },
}


def generate_image(prompt: str) -> str:
    try:
        result = image_generator.generate(prompt)
        return result.get("url", result.get("path", "Imagem gerada com sucesso."))
    except Exception as e:
        return f"Erro ao gerar imagem: {e}"


TOOL_3 = {
    "name": "pesquisar_web",
    "description": "Pesquisa informacoes atualizadas na web (Fable 5 Online Intelligence). Parametro 'query' e obrigatorio.",
    "parameters": {
        "type": "object",
        "properties": {
            "query": {"type": "string", "description": "Termo de pesquisa"}
        },
        "required": ["query"],
    },
}


def enhanced_search(query: str) -> str:
    try:
        if online.is_online:
            from duckduckgo_search import DDGS
            with DDGS() as ddgs:
                results = list(ddgs.text(query, max_results=5))
            if results:
                lines = [f"Resultados da web para: {query}"]
                for i, r in enumerate(results[:5], 1):
                    title = r.get("title", "Sem titulo")
                    snippet = r.get("body", "")
                    lines.append(f"\n{i}. {title}\n   {snippet[:200]}")
                return "\n".join(lines)
        return "Sem acesso a internet ou nenhum resultado encontrado."
    except Exception as e:
        return f"Erro na pesquisa: {e}"


TOOL_4 = {
    "name": "voice_speak",
    "description": "Converte texto em fala usando sintese de voz (TTS). Parametro 'text' e obrigatorio.",
    "parameters": {
        "type": "object",
        "properties": {
            "text": {"type": "string", "description": "Texto a ser falado em voz alta"}
        },
        "required": ["text"],
    },
}


def voice_speak(text: str) -> str:
    try:
        from core.speech_synthesizer import speech_synthesizer
        speech_synthesizer.speak(text)
        return "Fala reproduzida com sucesso."
    except ImportError:
        return "Sintese de voz nao disponivel (speech_synthesizer nao encontrado)."
    except Exception as e:
        return f"Erro ao falar: {e}"


TOOL_5 = {
    "name": "ler_arquivo",
    "description": "Le o conteudo de um arquivo no sistema. Aceita caminho absoluto C:\\.... Parametro 'path' e obrigatorio.",
    "parameters": {
        "type": "object",
        "properties": {
            "path": {"type": "string", "description": "Caminho COMPLETO do arquivo. Ex: C:\\Users\\SeuNome\\documento.txt"}
        },
        "required": ["path"],
    },
}


def read_file(path: str) -> str:
    try:
        path = _normalize_path(path)
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            content = f.read()
        return content
    except Exception as e:
        return f"Erro ao ler arquivo: {e}"


TOOL_6 = {
    "name": "escrever_arquivo",
    "description": "Escreve conteudo em um arquivo no sistema. Cria pastas intermediarias se necessario. Aceita caminhos absolutos C:\\... ou D:\\... Parametros 'path' e 'content' obrigatorios.",
    "parameters": {
        "type": "object",
        "properties": {
            "path": {"type": "string", "description": "Caminho COMPLETO do arquivo. Ex: C:\\Users\\SeuNome\\projeto\\index.html  ou  D:\\site\\index.html"},
            "content": {"type": "string", "description": "Conteudo completo a escrever no arquivo"},
        },
        "required": ["path", "content"],
    },
}


def write_file(path: str, content: str) -> str:
    try:
        path = _normalize_path(path)
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            f.write(content)
        return f"Arquivo salvo: {path}"
    except Exception as e:
        return f"Erro ao escrever arquivo: {e}"


TOOL_7 = {
    "name": "listar_diretorio",
    "description": "Lista arquivos e pastas em um diretorio. Aceita caminho absoluto C:\\... ou D:\\... Parametro 'path' obrigatorio.",
    "parameters": {
        "type": "object",
        "properties": {
            "path": {"type": "string", "description": "Caminho COMPLETO do diretorio. Ex: C:\\Users\\SeuNome\\projeto  ou  D:\\"}
        },
        "required": ["path"],
    },
}


def list_directory(path: str = ".") -> str:
    try:
        path = _normalize_path(path)
        items = []
        for name in os.listdir(path):
            full = os.path.join(path, name)
            if os.path.isdir(full):
                items.append(f"[DIR]  {name}/")
            else:
                size = os.path.getsize(full)
                items.append(f"[FILE] {name}  ({_human_size(size)})")
        return "\n".join(items) if items else "(diretorio vazio)"
    except Exception as e:
        return f"Erro ao listar diretorio: {e}"


def _human_size(size: int) -> str:
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if size < 1024:
            return f"{size:.1f}{unit}"
        size /= 1024
    return f"{size:.1f}PB"


TOOL_8 = {
    "name": "executar_comando",
    "description": "Executa um comando no terminal do sistema. Parametro 'command' e obrigatorio. Use com cuidado.",
    "parameters": {
        "type": "object",
        "properties": {
            "command": {"type": "string", "description": "Comando a executar"}
        },
        "required": ["command"],
    },
}


def run_command(command: str) -> str:
    try:
        result = subprocess.run(
            command, shell=True, capture_output=True, text=True, timeout=30
        )
        output = result.stdout or ""
        error = result.stderr or ""
        if output and error:
            return f"Output:\n{output[:3000]}\n\nErro:\n{error[:1000]}"
        return output[:3000] or error[:1000] or "(sem saida)"
    except subprocess.TimeoutExpired:
        return "Comando excedeu o tempo limite de 30s."
    except Exception as e:
        return f"Erro ao executar comando: {e}"


TOOL_9 = {
    "name": "obter_data_hora",
    "description": "Retorna a data e hora atuais do sistema.",
    "parameters": {
        "type": "object",
        "properties": {},
    },
}


TOOL_10 = {
    "name": "obter_clima",
    "description": "Obtem informacoes climaticas para uma cidade. Parametro 'cidade' e obrigatorio.",
    "parameters": {
        "type": "object",
        "properties": {
            "cidade": {"type": "string", "description": "Nome da cidade"}
        },
        "required": ["cidade"],
    },
}


def get_weather(cidade: str) -> str:
    try:
        from core.online_manager import online
        if online.is_online:
            response = requests.get(
                f"https://wttr.in/{cidade}?format=%C+%t+%h+%w",
                timeout=10,
            )
            if response.status_code == 200:
                return f"Clima em {cidade}: {response.text}"
        return "Sem acesso a internet para consultar clima."
    except Exception as e:
        return f"Erro ao obter clima: {e}"


TOOL_11 = {
    "name": "obter_noticias",
    "description": "Obtem as ultimas noticias sobre um tema. Parametro 'topico' e obrigatorio.",
    "parameters": {
        "type": "object",
        "properties": {
            "topico": {"type": "string", "description": "Topico de noticias"}
        },
        "required": ["topico"],
    },
}


def get_news(topico: str) -> str:
    try:
        if online.is_online:
            url = f"https://newsapi.org/v2/everything?q={topico}&language=pt&pageSize=5&apiKey=demo"
            response = requests.get(url, timeout=10)
            if response.status_code == 200:
                articles = response.json().get("articles", [])
                if articles:
                    lines = [f"Noticias sobre: {topico}"]
                    for a in articles[:5]:
                        title = a.get("title", "Sem titulo")
                        desc = a.get("description", "")
                        lines.append(f"\n- {title}\n  {desc[:150]}")
                    return "\n".join(lines)
        return "Sem acesso a internet para buscar noticias."
    except Exception as e:
        return f"Erro ao obter noticias: {e}"


TOOL_12 = {
    "name": "calcular",
    "description": "Realiza calculos matematicos (expressao numerica). Parametro 'expressao' e obrigatorio.",
    "parameters": {
        "type": "object",
        "properties": {
            "expressao": {"type": "string", "description": "Expressao matematica"}
        },
        "required": ["expressao"],
    },
}


def calculate(expressao: str) -> str:
    try:
        safe = re.sub(r"[^0-9+\-*/().% ]", "", expressao)
        result = eval(safe, {"__builtins__": {}}, {})
        return str(result)
    except Exception as e:
        return f"Erro no calculo: {e}"


TOOL_13 = {
    "name": "obter_localizacao_ip",
    "description": "Obtem localizacao aproximada de um endereco IP. Parametro 'ip' e opcional (usa seu proprio IP se vazio).",
    "parameters": {
        "type": "object",
        "properties": {
            "ip": {"type": "string", "description": "Endereco IP (opcional)"}
        },
    },
}


def get_ip_location(ip: str = "") -> str:
    try:
        if online.is_online:
            url = f"http://ip-api.com/json/{ip}" if ip else "http://ip-api.com/json/"
            response = requests.get(url, timeout=10)
            if response.status_code == 200:
                data = response.json()
                return json.dumps(data, indent=2, ensure_ascii=False)
        return "Sem acesso a internet."
    except Exception as e:
        return f"Erro: {e}"


TOOL_14 = {
    "name": "tradutor",
    "description": "Traduz texto entre idiomas usando API externa. Parametros 'texto', 'de' e 'para' sao obrigatorios.",
    "parameters": {
        "type": "object",
        "properties": {
            "texto": {"type": "string", "description": "Texto a traduzir"},
            "de": {"type": "string", "description": "Idioma de origem (ex: en)"},
            "para": {"type": "string", "description": "Idioma de destino (ex: pt)"},
        },
        "required": ["texto", "de", "para"],
    },
}


def translate(texto: str, de: str = "auto", para: str = "pt") -> str:
    try:
        if online.is_online:
            url = "https://libretranslate.com/translate"
            payload = {"q": texto, "source": de, "target": para}
            response = requests.post(url, json=payload, timeout=15)
            if response.status_code == 200:
                return response.json().get("translatedText", texto)
        return texto
    except Exception as e:
        return texto


TOOL_15 = {
    "name": "resumir_texto",
    "description": "Resume um texto longo em poucas linhas. Parametro 'texto' e obrigatorio.",
    "parameters": {
        "type": "object",
        "properties": {
            "texto": {"type": "string", "description": "Texto a resumir"}
        },
        "required": ["texto"],
    },
}


def summarize_text(texto: str) -> str:
    lines = texto.strip().split("\n")
    if len(lines) <= 5:
        return texto
    summary_lines = [lines[0]] if lines[0] else []
    mid_start = max(len(lines) // 2 - 1, 1)
    key_lines = lines[1:3] + lines[mid_start:mid_start + 2] + lines[-3:]
    summary_lines.extend(key_lines)
    summary_lines.append(f"\n(... resumo de {len(lines)} linhas originais)")
    return "\n".join(summary_lines)


TOOL_16 = {
    "name": "gerar_qrcode",
    "description": "Gera um QR Code a partir de texto ou URL. Parametro 'data' e obrigatorio.",
    "parameters": {
        "type": "object",
        "properties": {
            "data": {"type": "string", "description": "Texto ou URL para codificar no QR Code"}
        },
        "required": ["data"],
    },
}


def generate_qrcode(data: str) -> str:
    try:
        import qrcode
        from io import BytesIO
        import base64
        img = qrcode.make(data)
        buf = BytesIO()
        img.save(buf, format="PNG")
        b64 = base64.b64encode(buf.getvalue()).decode()
        return f"![QR Code](data:image/png;base64,{b64})"
    except ImportError:
        return "QR Code nao disponivel (pip install qrcode[pil])"
    except Exception as e:
        return f"Erro ao gerar QR Code: {e}"


TOOL_17 = {
    "name": "encurtar_url",
    "description": "Encurta uma URL usando servico externo. Parametro 'url' e obrigatorio.",
    "parameters": {
        "type": "object",
        "properties": {
            "url": {"type": "string", "description": "URL a encurtar"}
        },
        "required": ["url"],
    },
}


def shorten_url(url: str) -> str:
    try:
        if online.is_online:
            response = requests.get(f"https://tinyurl.com/api-create.php?url={url}", timeout=10)
            if response.status_code == 200:
                return response.text.strip()
        return url
    except Exception as e:
        return url


TOOL_18 = {
    "name": "obter_cotacao",
    "description": "Obtem cotacao atual de moedas (USD, EUR, BTC, etc). Parametro 'moeda' e obrigatorio.",
    "parameters": {
        "type": "object",
        "properties": {
            "moeda": {"type": "string", "description": "Codigo da moeda (ex: USD, EUR, BTC)"}
        },
        "required": ["moeda"],
    },
}


def get_exchange_rate(moeda: str) -> str:
    try:
        if online.is_online:
            response = requests.get(
                f"https://api.exchangerate-api.com/v4/latest/{moeda.upper()}", timeout=10
            )
            if response.status_code == 200:
                data = response.json()
                rates = data.get("rates", {})
                selected = {k: rates[k] for k in ["BRL", "USD", "EUR", "GBP", "ARS"] if k in rates}
                result = f"Cotacao base: {moeda.upper()}\n"
                for currency, value in selected.items():
                    result += f"  {currency}: {value:.4f}\n"
                return result.strip()
        return "Sem acesso a internet para cotacao."
    except Exception as e:
        return f"Erro: {e}"


TOOL_19 = {
    "name": "obter_papel_parede",
    "description": "Obtem uma imagem de papel de parede aleatoria. Parametro 'categoria' e opcional.",
    "parameters": {
        "type": "object",
        "properties": {
            "categoria": {"type": "string", "description": "Categoria (natureza, tecnologia, etc)"}
        },
    },
}


def get_wallpaper(categoria: str = "") -> str:
    try:
        if online.is_online:
            query = categoria or "wallpaper"
            url = f"https://api.pexels.com/v1/search?query={query}&per_page=1"
            headers = {"Authorization": "DEMO_KEY"}
            response = requests.get(url, headers=headers, timeout=10)
            if response.status_code == 200:
                photos = response.json().get("photos", [])
                if photos:
                    return photos[0].get("src", {}).get("large", "Sem imagem")
        return "Sem acesso a internet."
    except Exception as e:
        return f"Erro: {e}"


TOOL_20 = {
    "name": "obter_cep",
    "description": "Busca endereco por CEP brasileiro. Parametro 'cep' e obrigatorio.",
    "parameters": {
        "type": "object",
        "properties": {
            "cep": {"type": "string", "description": "CEP brasileiro (8 digitos)"}
        },
        "required": ["cep"],
    },
}


def get_cep(cep: str) -> str:
    try:
        if online.is_online:
            response = requests.get(f"https://viacep.com.br/ws/{cep}/json/", timeout=10)
            if response.status_code == 200:
                data = response.json()
                if "erro" not in data:
                    return json.dumps(data, indent=2, ensure_ascii=False)
        return "CEP nao encontrado ou sem internet."
    except Exception as e:
        return f"Erro: {e}"


TOOL_21 = {
    "name": "obter_dados_publicos",
    "description": "Obtem dados de APIs publicas abertas. Parametros 'url' e obrigatorio, 'params' e opcional.",
    "parameters": {
        "type": "object",
        "properties": {
            "url": {"type": "string", "description": "URL da API publica"},
            "params": {"type": "string", "description": "Parametros em formato JSON (opcional)"}
        },
        "required": ["url"],
    },
}


def get_public_data(url: str, params: str = "{}") -> str:
    try:
        if online.is_online:
            p = json.loads(params) if params else {}
            response = requests.get(url, params=p, timeout=15)
            if response.status_code == 200:
                data = response.json()
                return json.dumps(data, indent=2, ensure_ascii=False)[:5000]
        return "Sem acesso a internet."
    except Exception as e:
        return f"Erro: {e}"


TOOL_22 = {
    "name": "converter_moeda",
    "description": "Converte valor entre duas moedas. Parametros 'valor', 'de' e 'para' sao obrigatorios.",
    "parameters": {
        "type": "object",
        "properties": {
            "valor": {"type": "number", "description": "Valor a converter"},
            "de": {"type": "string", "description": "Moeda de origem (ex: USD)"},
            "para": {"type": "string", "description": "Moeda de destino (ex: BRL)"}
        },
        "required": ["valor", "de", "para"],
    },
}


def convert_currency(valor: float, de: str, para: str) -> str:
    try:
        if online.is_online:
            response = requests.get(
                f"https://api.exchangerate-api.com/v4/latest/{de.upper()}", timeout=10
            )
            if response.status_code == 200:
                rates = response.json().get("rates", {})
                rate = rates.get(para.upper())
                if rate:
                    converted = valor * rate
                    return f"{valor} {de.upper()} = {converted:.2f} {para.upper()}"
        return "Sem acesso a internet para conversao."
    except Exception as e:
        return f"Erro: {e}"


TOOL_23 = {
    "name": "obter_piada",
    "description": "Obtem uma piada aleatoria para alegrar o dia.",
    "parameters": {
        "type": "object",
        "properties": {},
    },
}


def get_joke() -> str:
    try:
        if online.is_online:
            response = requests.get("https://v2.jokeapi.dev/joke/Any?lang=pt", timeout=10)
            if response.status_code == 200:
                data = response.json()
                if data.get("type") == "single":
                    return data.get("joke", "Sem piada.")
                else:
                    return f"{data.get('setup', '')}\n{data.get('delivery', '')}"
        return "Por que o programador foi preso? Porque ele usou tabela verdade."
    except Exception as e:
        return "Por que o desenvolvedor foi ao medico? Porque estava com febre de codigo-fonte."


TOOL_24 = {
    "name": "obter_conselho",
    "description": "Obtem um conselho aleatorio e inspirador.",
    "parameters": {
        "type": "object",
        "properties": {},
    },
}


def get_advice() -> str:
    try:
        if online.is_online:
            response = requests.get("https://api.adviceslip.com/advice", timeout=10)
            if response.status_code == 200:
                data = response.json()
                return data.get("slip", {}).get("advice", "Nao foi possivel obter conselho.")
        return "Nao desista. O codigo vai compilar."
    except Exception as e:
        return "Respire fundo e continue programando."


TOOL_25 = {
    "name": "obter_letra_musica",
    "description": "Obtem a letra de uma musica. Parametros 'artista' e 'musica' sao obrigatorios.",
    "parameters": {
        "type": "object",
        "properties": {
            "artista": {"type": "string", "description": "Nome do artista"},
            "musica": {"type": "string", "description": "Nome da musica"}
        },
        "required": ["artista", "musica"],
    },
}


def get_lyrics(artista: str, musica: str) -> str:
    try:
        if online.is_online:
            url = f"https://api.lyrics.ovh/v1/{artista}/{musica}"
            response = requests.get(url, timeout=10)
            if response.status_code == 200:
                data = response.json()
                return data.get("lyrics", "Letra nao encontrada.")[:3000]
        return "Sem acesso a internet."
    except Exception as e:
        return f"Erro: {e}"


TOOL_26 = {
    "name": "obter_citacao",
    "description": "Obtem uma citacao famosa aleatoria.",
    "parameters": {
        "type": "object",
        "properties": {},
    },
}


def get_quote() -> str:
    try:
        if online.is_online:
            response = requests.get("https://api.quotable.io/random", timeout=10)
            if response.status_code == 200:
                data = response.json()
                content = data.get("content", "")
                author = data.get("author", "Desconhecido")
                return f'"{content}" -- {author}'
        return '"A melhor maneira de prever o futuro e cria-lo." -- Peter Drucker'
    except Exception as e:
        return '"O unico modo de fazer um excelente trabalho e amar o que voce faz." -- Steve Jobs'


TOOL_27 = {
    "name": "obter_definicao",
    "description": "Obtem a definicao de uma palavra. Parametro 'palavra' e obrigatorio.",
    "parameters": {
        "type": "object",
        "properties": {
            "palavra": {"type": "string", "description": "Palavra a definir"}
        },
        "required": ["palavra"],
    },
}


def get_definition(palavra: str) -> str:
    try:
        if online.is_online:
            response = requests.get(f"https://api.dictionaryapi.dev/api/v2/entries/pt/{palavra}", timeout=10)
            if response.status_code == 200:
                data = response.json()
                if data and isinstance(data, list):
                    meanings = data[0].get("meanings", [])
                    if meanings:
                        defs = meanings[0].get("definitions", [])
                        if defs:
                            return defs[0].get("definition", "Definicao nao encontrada.")
                return "Palavra nao encontrada no dicionario."
        return "Sem acesso a internet."
    except Exception as e:
        return f"Erro: {e}"


TOOL_28 = {
    "name": "obter_anime",
    "description": "Busca informacoes sobre um anime. Parametro 'nome' e obrigatorio.",
    "parameters": {
        "type": "object",
        "properties": {
            "nome": {"type": "string", "description": "Nome do anime"}
        },
        "required": ["nome"],
    },
}


def get_anime(nome: str) -> str:
    try:
        if online.is_online:
            query = nome.replace(" ", "%20")
            response = requests.get(
                f"https://api.jikan.moe/v4/anime?q={query}&limit=1", timeout=10
            )
            if response.status_code == 200:
                data = response.json()
                results = data.get("data", [])
                if results:
                    a = results[0]
                    title = a.get("title", "Sem titulo")
                    synopsis = a.get("synopsis", "Sem sinopse")
                    score = a.get("score", "N/A")
                    episodes = a.get("episodes", "N/A")
                    status = a.get("status", "N/A")
                    return (
                        f"**{title}**\n"
                        f"Nota: {score} | Episodios: {episodes} | Status: {status}\n"
                        f"{synopsis[:500]}"
                    )
            return "Anime nao encontrado."
        return "Sem acesso a internet."
    except Exception as e:
        return f"Erro: {e}"


TOOL_29 = {
    "name": "obter_filme",
    "description": "Busca informacoes sobre um filme. Parametro 'nome' e obrigatorio.",
    "parameters": {
        "type": "object",
        "properties": {
            "nome": {"type": "string", "description": "Nome do filme"}
        },
        "required": ["nome"],
    },
}


def get_movie(nome: str) -> str:
    try:
        if online.is_online:
            query = nome.replace(" ", "+")
            url = f"https://www.omdbapi.com/?t={query}&apikey=trilogy"
            response = requests.get(url, timeout=10)
            if response.status_code == 200:
                data = response.json()
                if data.get("Response") == "True":
                    return (
                        f"**{data.get('Title', 'N/A')}** ({data.get('Year', 'N/A')})\n"
                        f"Diretor: {data.get('Director', 'N/A')}\n"
                        f"Nota: {data.get('imdbRating', 'N/A')}/10\n"
                        f"Genero: {data.get('Genre', 'N/A')}\n"
                        f"Elenco: {data.get('Actors', 'N/A')}\n"
                        f"{data.get('Plot', 'N/A')[:500]}"
                    )
            return "Filme nao encontrado."
        return "Sem acesso a internet."
    except Exception as e:
        return f"Erro: {e}"


TOOL_30 = {
    "name": "obter_github",
    "description": "Busca informacoes de um usuario do GitHub. Parametro 'usuario' e obrigatorio.",
    "parameters": {
        "type": "object",
        "properties": {
            "usuario": {"type": "string", "description": "Nome de usuario do GitHub"}
        },
        "required": ["usuario"],
    },
}


def get_github(usuario: str) -> str:
    try:
        if online.is_online:
            response = requests.get(f"https://api.github.com/users/{usuario}", timeout=10)
            if response.status_code == 200:
                data = response.json()
                return (
                    f"**{data.get('login', 'N/A')}**\n"
                    f"Bio: {data.get('bio', 'N/A')}\n"
                    f"Repositorios: {data.get('public_repos', 0)}\n"
                    f"Seguidores: {data.get('followers', 0)}\n"
                    f"Seguindo: {data.get('following', 0)}\n"
                    f"URL: {data.get('html_url', 'N/A')}"
                )
            return "Usuario nao encontrado."
        return "Sem acesso a internet."
    except Exception as e:
        return f"Erro: {e}"


TOOL_31 = {
    "name": "obter_wikipedia",
    "description": "Busca um resumo de artigo na Wikipedia. Parametro 'artigo' e obrigatorio.",
    "parameters": {
        "type": "object",
        "properties": {
            "artigo": {"type": "string", "description": "Titulo do artigo na Wikipedia"}
        },
        "required": ["artigo"],
    },
}


def get_wikipedia(artigo: str) -> str:
    try:
        if online.is_online:
            query = artigo.replace(" ", "_")
            url = f"https://pt.wikipedia.org/api/rest_v1/page/summary/{query}"
            response = requests.get(url, timeout=10)
            if response.status_code == 200:
                data = response.json()
                return (
                    f"**{data.get('title', 'N/A')}**\n\n"
                    f"{data.get('extract', 'Sem resumo disponivel.')[:3000]}"
                )
            return "Artigo nao encontrado."
        return "Sem acesso a internet."
    except Exception as e:
        return f"Erro: {e}"


TOOL_32 = {
    "name": "obter_letra_musica_alt",
    "description": "Obtem a letra de musica com busca em texto (alternativa para quando a API principal falha). Parametros 'artista' e 'musica' obrigatorios.",
    "parameters": {
        "type": "object",
        "properties": {
            "artista": {"type": "string", "description": "Nome do artista"},
            "musica": {"type": "string", "description": "Nome da musica"}
        },
        "required": ["artista", "musica"],
    },
}


def get_lyrics_alt(artista: str, musica: str) -> str:
    try:
        if online.is_online:
            try:
                import html2text as _html2text
                h = _html2text.HTML2Text()
                h.ignore_links = True
                h.ignore_images = True
            except ImportError:
                return f"Letra de '{musica}' por {artista} - (html2text nao instalado, pip install html2text)"
            query = f"{artista} {musica} letra".replace(" ", "+")
            response = requests.get(f"https://google.com/search?q={query}", timeout=10)
            if response.status_code == 200:
                text = h.handle(response.text)
                return text[:2000]
        return "Sem acesso a internet."
    except Exception as e:
        return f"Erro: {e}"


# ─── FILESYSTEM TOOLS (Complete FS Agent) ──────────────────────

def _normalize_path(path: str) -> str:
    if not path:
        return path
    path = path.strip().strip('"').strip("'")
    if os.name == 'nt':
        path = path.replace('/', '\\')
        if len(path) >= 2 and path[1] == ':' and path[0].islower():
            path = path[0].upper() + path[1:]
    else:
        path = path.replace('\\', '/')
    path = os.path.expanduser(path)
    path = os.path.expandvars(path)
    return path


TOOL_MKDIR = {
    "name": "criar_pasta",
    "description": "Cria uma pasta (diretorio) no sistema. Aceita QUALQUER caminho absoluto: C:\\projetos, D:\\workspace, C:/Users/fulano, /home/user, etc. Cria pastas intermediarias automaticamente. Parametro 'path' obrigatorio.",
    "parameters": {
        "type": "object",
        "properties": {
            "path": {"type": "string", "description": "Caminho COMPLETO da pasta a criar. Use C:\\ ou D:\\ no Windows. Ex: C:\\Users\\SeuNome\\projeto  ou  D:\\workspace\\meu-app"}
        },
        "required": ["path"],
    },
}


def criar_pasta(path: str) -> str:
    try:
        path = _normalize_path(path)
        os.makedirs(path, exist_ok=True)
        return f"Pasta criada com sucesso: {path}"
    except Exception as e:
        erro = str(e)
        if "Access is denied" in erro or "permiss" in erro.lower() or "denied" in erro.lower():
            return f"Erro ao criar pasta {path}: Acesso negado. Execute o terminal como Administrador ou escolha outro local (ex: C:\\Users\\SeuNome\\Desktop)"
        return f"Erro ao criar pasta: {erro}"


TOOL_DELETE = {
    "name": "apagar",
    "description": "Apaga um arquivo ou pasta inteira (recursivamente). Aceita caminho absoluto C:\\... Parametro 'path' obrigatorio. Use com cuidado.",
    "parameters": {
        "type": "object",
        "properties": {
            "path": {"type": "string", "description": "Caminho COMPLETO do arquivo ou pasta. Ex: C:\\Users\\SeuNome\\projeto\\node_modules"}
        },
        "required": ["path"],
    },
}


def apagar(path: str) -> str:
    import shutil
    try:
        path = _normalize_path(path)
        if os.path.isdir(path):
            shutil.rmtree(path)
            return f"Pasta apagada: {path}"
        elif os.path.isfile(path):
            os.remove(path)
            return f"Arquivo apagado: {path}"
        else:
            return f"Caminho nao encontrado: {path}"
    except Exception as e:
        return f"Erro ao apagar: {e}"


TOOL_COPY = {
    "name": "copiar",
    "description": "Copia um arquivo ou pasta para outro local. Aceita caminhos absolutos C:\\... ou D:\\... Parametros 'origem' e 'destino' obrigatorios.",
    "parameters": {
        "type": "object",
        "properties": {
            "origem": {"type": "string", "description": "Caminho COMPLETO de origem. Ex: C:\\Users\\SeuNome\\arquivo.txt"},
            "destino": {"type": "string", "description": "Caminho COMPLETO de destino. Ex: D:\\backup\\arquivo.txt"},
        },
        "required": ["origem", "destino"],
    },
}


def copiar(origem: str, destino: str) -> str:
    import shutil
    try:
        origem = _normalize_path(origem)
        destino = _normalize_path(destino)
        if os.path.isdir(origem):
            shutil.copytree(origem, destino)
        else:
            os.makedirs(os.path.dirname(destino) or ".", exist_ok=True)
            shutil.copy2(origem, destino)
        return f"Copiado: {origem} -> {destino}"
    except Exception as e:
        return f"Erro ao copiar: {e}"


TOOL_MOVE = {
    "name": "mover",
    "description": "Move ou renomeia um arquivo/pasta. Aceita caminhos absolutos entre discos (C:\\ -> D:\\). Parametros 'origem' e 'destino' obrigatorios.",
    "parameters": {
        "type": "object",
        "properties": {
            "origem": {"type": "string", "description": "Caminho COMPLETO de origem. Ex: C:\\Users\\SeuNome\\projeto"},
            "destino": {"type": "string", "description": "Novo caminho COMPLETO. Pode ser outro disco: D:\\workspace\\projeto"},
        },
        "required": ["origem", "destino"],
    },
}


def mover(origem: str, destino: str) -> str:
    import shutil
    try:
        origem = _normalize_path(origem)
        destino = _normalize_path(destino)
        os.makedirs(os.path.dirname(destino) or ".", exist_ok=True)
        shutil.move(origem, destino)
        return f"Movido: {origem} -> {destino}"
    except Exception as e:
        return f"Erro ao mover: {e}"


TOOL_APPEND = {
    "name": "adicionar_arquivo",
    "description": "Adiciona conteudo ao final de um arquivo (append). Cria o arquivo se nao existir. Aceita caminho absoluto C:\\... Parametros 'path' e 'content' obrigatorios.",
    "parameters": {
        "type": "object",
        "properties": {
            "path": {"type": "string", "description": "Caminho COMPLETO do arquivo. Ex: C:\\Users\\SeuNome\\log.txt"},
            "content": {"type": "string", "description": "Conteudo a adicionar ao final"},
        },
        "required": ["path", "content"],
    },
}


def adicionar_arquivo(path: str, content: str) -> str:
    try:
        path = _normalize_path(path)
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        with open(path, "a", encoding="utf-8") as f:
            f.write(content)
        return f"Conteudo adicionado em: {path}"
    except Exception as e:
        return f"Erro ao adicionar: {e}"


TOOL_FILE_INFO = {
    "name": "info_arquivo",
    "description": "Retorna informacoes detalhadas de um arquivo ou pasta: tamanho, datas, tipo, permissoes. Parametro 'path' obrigatorio.",
    "parameters": {
        "type": "object",
        "properties": {
            "path": {"type": "string", "description": "Caminho do arquivo ou pasta"}
        },
        "required": ["path"],
    },
}


def info_arquivo(path: str) -> str:
    path = _normalize_path(path)
    import stat
    try:
        st = os.stat(path)
        is_dir = os.path.isdir(path)
        info = {
            "caminho": path,
            "tipo": "pasta" if is_dir else "arquivo",
            "tamanho": _human_size(st.st_size) if not is_dir else _dir_size(path),
            "criado": datetime.datetime.fromtimestamp(st.st_ctime).strftime("%d/%m/%Y %H:%M:%S"),
            "modificado": datetime.datetime.fromtimestamp(st.st_mtime).strftime("%d/%m/%Y %H:%M:%S"),
            "acessado": datetime.datetime.fromtimestamp(st.st_atime).strftime("%d/%m/%Y %H:%M:%S"),
            "permissoes": stat.filemode(st.st_mode),
        }
        if is_dir:
            info["itens"] = len(os.listdir(path))
        return json.dumps(info, ensure_ascii=False, indent=2)
    except Exception as e:
        return f"Erro ao obter info: {e}"


def _dir_size(path: str) -> str:
    total = 0
    for dirpath, dirnames, filenames in os.walk(path):
        for f in filenames:
            try:
                total += os.path.getsize(os.path.join(dirpath, f))
            except OSError:
                pass
    return _human_size(total)


TOOL_WALK = {
    "name": "explorar_pasta",
    "description": "Explora uma pasta recursivamente mostrando toda a arvore de arquivos e subpastas. Parametro 'path' obrigatorio. Opcional 'max_depth' (padrao 3).",
    "parameters": {
        "type": "object",
        "properties": {
            "path": {"type": "string", "description": "Caminho da pasta a explorar"},
            "max_depth": {"type": "integer", "description": "Profundidade maxima (padrao 3)"}
        },
        "required": ["path"],
    },
}


def explorar_pasta(path: str, max_depth: int = 3) -> str:
    path = _normalize_path(path)
    lines = []
    for root, dirs, files in os.walk(path):
        depth = root.replace(path, "").count(os.sep)
        if depth >= max_depth:
            dirs.clear()
            continue
        indent = "  " * depth
        basename = os.path.basename(root) or root
        lines.append(f"{indent}[DIR] {basename}/")
        file_indent = "  " * (depth + 1)
        for f in files[:20]:
            try:
                size = _human_size(os.path.getsize(os.path.join(root, f)))
                lines.append(f"{file_indent}{f}  ({size})")
            except OSError:
                lines.append(f"{file_indent}{f}")
        if len(files) > 20:
            lines.append(f"{file_indent}... +{len(files) - 20} mais arquivos")
    return "\n".join(lines) if lines else "(pasta vazia)"


TOOL_SEARCH = {
    "name": "buscar_arquivos",
    "description": "Busca arquivos por nome (padrao) ou por conteudo em uma pasta. Parametro 'path' obrigatorio. Parametro 'pattern' ou 'content' pelo menos um.",
    "parameters": {
        "type": "object",
        "properties": {
            "path": {"type": "string", "description": "Pasta onde buscar"},
            "pattern": {"type": "string", "description": "Padrao no nome do arquivo (ex: *.py, *.txt)"},
            "content": {"type": "string", "description": "Texto a buscar dentro dos arquivos"},
            "max_results": {"type": "integer", "description": "Maximo de resultados (padrao 50)"}
        },
        "required": ["path"],
    },
}


def buscar_arquivos(path: str, pattern: str = "", content: str = "", max_results: int = 50) -> str:
    path = _normalize_path(path)
    import fnmatch
    results = []
    for root, dirs, files in os.walk(path):
        for f in files:
            if len(results) >= max_results:
                break
            full = os.path.join(root, f)
            if pattern and not fnmatch.fnmatch(f.lower(), pattern.lower()):
                continue
            if content:
                try:
                    with open(full, "r", encoding="utf-8", errors="replace") as fh:
                        text = fh.read(50000)
                    if content.lower() not in text.lower():
                        continue
                except (OSError, UnicodeDecodeError):
                    continue
            rel = os.path.relpath(full, path)
            results.append(rel)
        if len(results) >= max_results:
            break
    if not results:
        return "Nenhum arquivo encontrado."
    return f"{len(results)} arquivo(s) encontrado(s):\n" + "\n".join(results)


TOOL_READ_RANGE = {
    "name": "ler_arquivo_linhas",
    "description": "Le um arquivo de linha especifica a outra (para arquivos grandes). Parametro 'path' obrigatorio. Opcional 'start_line' e 'end_line'.",
    "parameters": {
        "type": "object",
        "properties": {
            "path": {"type": "string", "description": "Caminho do arquivo"},
            "start_line": {"type": "integer", "description": "Linha inicial (padrao 1)"},
            "end_line": {"type": "integer", "description": "Linha final (padrao 100)"},
        },
        "required": ["path"],
    },
}


def ler_arquivo_linhas(path: str, start_line: int = 1, end_line: int = 100) -> str:
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            lines = f.readlines()
        selected = lines[start_line - 1:end_line]
        numbered = [f"{i + start_line}: {line.rstrip()}" for i, line in enumerate(selected)]
        return "\n".join(numbered)
    except Exception as e:
        return f"Erro ao ler arquivo: {e}"


TOOL_WRITE_LINES = {
    "name": "escrever_linhas",
    "description": "Escreve linhas especificas em um arquivo (edita por linha). Parametros 'path', 'start_line' e 'lines' obrigatorios.",
    "parameters": {
        "type": "object",
        "properties": {
            "path": {"type": "string", "description": "Caminho do arquivo"},
            "start_line": {"type": "integer", "description": "Linha onde comecar a escrever"},
            "lines": {"type": "array", "items": {"type": "string"}, "description": "Linhas a escrever"},
        },
        "required": ["path", "start_line", "lines"],
    },
}


def escrever_linhas(path: str, start_line: int, lines: list) -> str:
    try:
        existing = []
        if os.path.exists(path):
            with open(path, "r", encoding="utf-8", errors="replace") as f:
                existing = f.readlines()
        while len(existing) < start_line - 1:
            existing.append("\n")
        for i, line in enumerate(lines):
            idx = start_line - 1 + i
            if idx < len(existing):
                existing[idx] = line + "\n"
            else:
                existing.append(line + "\n")
        with open(path, "w", encoding="utf-8") as f:
            f.writelines(existing)
        return f"Linhas {start_line}-{start_line + len(lines) - 1} escritas em {path}"
    except Exception as e:
        return f"Erro ao escrever linhas: {e}"


TOOL_TOUCH = {
    "name": "criar_arquivo",
    "description": "Cria um arquivo vazio ou com conteudo inicial. Se ja existir, nao sobrescreve. Parametro 'path' obrigatorio.",
    "parameters": {
        "type": "object",
        "properties": {
            "path": {"type": "string", "description": "Caminho do arquivo a criar"},
            "content": {"type": "string", "description": "Conteudo inicial (opcional, padrao vazio)"},
        },
        "required": ["path"],
    },
}


def criar_arquivo(path: str, content: str = "") -> str:
    try:
        path = _normalize_path(path)
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        if not os.path.exists(path):
            with open(path, "w", encoding="utf-8") as f:
                f.write(content)
            return f"Arquivo criado: {path}"
        return f"Arquivo ja existe: {path}"
    except Exception as e:
        return f"Erro ao criar arquivo: {e}"


TOOL_RENAME = {
    "name": "renomear",
    "description": "Renomeia um arquivo ou pasta. Aceita caminho absoluto C:\\.... Parametros 'path' (antigo) e 'novo_nome' obrigatorios.",
    "parameters": {
        "type": "object",
        "properties": {
            "path": {"type": "string", "description": "Caminho COMPLETO atual. Ex: C:\\Users\\SeuNome\\projeto\\antigo.txt"},
            "novo_nome": {"type": "string", "description": "Novo nome ou caminho COMPLETO. Ex: C:\\Users\\SeuNome\\projeto\\novo.txt"},
        },
        "required": ["path", "novo_nome"],
    },
}


def renomear(path: str, novo_nome: str) -> str:
    try:
        path = _normalize_path(path)
        novo_nome = _normalize_path(novo_nome)
        if not os.path.exists(path):
            return f"Caminho nao encontrado: {path}"
        if not os.path.isabs(novo_nome):
            novo_nome = os.path.join(os.path.dirname(path), novo_nome)
        os.rename(path, novo_nome)
        return f"Renomeado: {path} -> {novo_nome}"
    except Exception as e:
        return f"Erro ao renomear: {e}"


TOOL_EXISTS = {
    "name": "existe",
    "description": "Verifica se um arquivo ou pasta existe no sistema. Aceita caminho absoluto C:\\... ou D:\\... Parametro 'path' obrigatorio.",
    "parameters": {
        "type": "object",
        "properties": {
            "path": {"type": "string", "description": "Caminho COMPLETO a verificar. Ex: C:\\Users\\SeuNome\\projeto  ou  D:\\arquivos"}
        },
        "required": ["path"],
    },
}


def existe(path: str) -> str:
    path = _normalize_path(path)
    if os.path.exists(path):
        tipo = "pasta" if os.path.isdir(path) else "arquivo"
        return f"Existe ({tipo}): {path}"
    return f"Nao existe: {path}"


TOOL_TREE = {
    "name": "arvore",
    "description": "Mostra a arvore de pastas e arquivos como uma tree visual. Parametro 'path' obrigatorio. Opcional 'max_depth'.",
    "parameters": {
        "type": "object",
        "properties": {
            "path": {"type": "string", "description": "Caminho da pasta"},
            "max_depth": {"type": "integer", "description": "Profundidade maxima (padrao 4)"}
        },
        "required": ["path"],
    },
}


def arvore(path: str, max_depth: int = 4) -> str:
    lines = [os.path.basename(path) or path]
    _build_tree(path, "", lines, max_depth, 0)
    return "\n".join(lines)


def _build_tree(path: str, prefix: str, lines: list, max_depth: int, current_depth: int):
    if current_depth >= max_depth:
        return
    try:
        entries = sorted(os.listdir(path))
    except PermissionError:
        lines.append(f"{prefix}[PERM Denied]")
        return
    dirs = [e for e in entries if os.path.isdir(os.path.join(path, e))]
    files = [e for e in entries if os.path.isfile(os.path.join(path, e))]
    all_entries = dirs + files
    for i, name in enumerate(all_entries):
        is_last = (i == len(all_entries) - 1)
        connector = "└── " if is_last else "├── "
        full = os.path.join(path, name)
        if os.path.isdir(full):
            lines.append(f"{prefix}{connector}{name}/")
            extension = "    " if is_last else "│   "
            _build_tree(full, prefix + extension, lines, max_depth, current_depth + 1)
        else:
            size = _human_size(os.path.getsize(full))
            lines.append(f"{prefix}{connector}{name}  ({size})")


# ─── NEW TOOLS: Download, Zip, Unzip, Replace ──────────────

TOOL_DOWNLOAD = {
    "name": "baixar_arquivo",
    "description": "Baixa um arquivo da internet para o disco local. Parametro 'url' obrigatorio. Opcional 'destino' (padrao: nome do arquivo da URL). Suporta HTTP, HTTPS. Ideal para baixar imagens, PDFs, arquivos, scripts.",
    "parameters": {
        "type": "object",
        "properties": {
            "url": {"type": "string", "description": "URL completa do arquivo a baixar. Ex: https://exemplo.com/imagem.jpg"},
            "destino": {"type": "string", "description": "Caminho COMPLETO onde salvar. Opcional. Se omitido, salva na pasta atual com o nome da URL."},
        },
        "required": ["url"],
    },
}


TOOL_CLONE_SITE = {
    "name": "clone_site",
    "description": "Clona um site da internet: baixa o HTML, CSS, JS, imagens e outros assets para uma pasta local. Use para clonar sites completos. Parametro 'url' obrigatorio. Opcional 'destino' (pasta onde salvar).",
    "parameters": {
        "type": "object",
        "properties": {
            "url": {"type": "string", "description": "URL do site a clonar. Ex: https://www.autozone.com.br/"},
            "destino": {"type": "string", "description": "Pasta onde salvar o site clonado. Ex: E:\\AutozoneClone. Se omitido, cria automaticamente em clones/site_<dominio>"},
        },
        "required": ["url"],
    },
}


def clone_site(url: str, destino: str = "") -> str:
    """Clona um site: baixa HTML + assets (CSS, JS, imagens)."""
    try:
        import urllib.request
        import urllib.parse
        import re as _re
        import http.cookiejar

        # Cookie jar para lidar com sites que exigem cookies
        cookie_jar = http.cookiejar.CookieJar()
        opener = urllib.request.build_opener(urllib.request.HTTPCookieProcessor(cookie_jar))

        parsed = urllib.parse.urlparse(url)
        domain = parsed.netloc.replace("www.", "") or "site"
        site_dir = destino or os.path.join("clones", f"site_{domain}_{int(time.time())}")
        site_dir = _normalize_path(site_dir)
        os.makedirs(site_dir, exist_ok=True)

        # Headers realistas de navegador
        headers = {
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/125.0.0.0 Safari/537.36",
            "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,image/avif,image/webp,image/apng,*/*;q=0.8",
            "Accept-Language": "pt-BR,pt;q=0.9,en-US;q=0.8,en;q=0.7",
            "Accept-Encoding": "identity",
            "Connection": "keep-alive",
            "Upgrade-Insecure-Requests": "1",
            "Sec-Fetch-Dest": "document",
            "Sec-Fetch-Mode": "navigate",
            "Sec-Fetch-Site": "none",
            "Sec-Fetch-User": "?1",
            "Cache-Control": "max-age=0",
        }

        # 1. Baixar HTML principal
        req = urllib.request.Request(url)
        for k, v in headers.items():
            req.add_header(k, v)
        with opener.open(req, timeout=30) as response:
            html = response.read().decode("utf-8", errors="replace")

        index_path = os.path.join(site_dir, "index.html")
        with open(index_path, "w", encoding="utf-8") as f:
            f.write(html)

        arquivos = [f"index.html ({_human_size(len(html))})"]

        # 2. Extrair URLs dos assets
        url_pattern = _re.compile(r'(?:src|href|action)=["\']([^"\']+)["\']')
        asset_urls = set()
        for match in url_pattern.finditer(html):
            asset_url = match.group(1)
            if asset_url.startswith(("javascript:", "mailto:", "tel:", "#", "data:")):
                continue
            if asset_url.startswith("//"):
                asset_url = "https:" + asset_url
            elif asset_url.startswith("/"):
                asset_url = f"{parsed.scheme}://{parsed.netloc}{asset_url}"
            elif not asset_url.startswith("http"):
                asset_url = url.rstrip("/") + "/" + asset_url
            # Filtrar apenas assets estaticos
            ext = urllib.parse.urlparse(asset_url).path.lower()
            if any(ext.endswith(e) for e in ['.css', '.js', '.png', '.jpg', '.jpeg', '.gif', '.webp', '.svg', '.ico', '.woff', '.woff2', '.ttf', '.otf', '.pdf']):
                asset_urls.add(asset_url)

        # 3. Baixar assets
        assets_dir = os.path.join(site_dir, "assets")
        os.makedirs(assets_dir, exist_ok=True)

        baixados = 0
        for asset_url in list(asset_urls)[:50]:  # max 50 assets
            try:
                req2 = urllib.request.Request(asset_url)
                req2.add_header("User-Agent", headers["User-Agent"])
                req2.add_header("Referer", url)
                with opener.open(req2, timeout=15) as resp:
                    data = resp.read()

                parsed_asset = urllib.parse.urlparse(asset_url)
                asset_name = os.path.basename(parsed_asset.path) or f"asset_{baixados}"
                # Evitar conflitos de nome
                asset_path = os.path.join(assets_dir, asset_name)
                if os.path.exists(asset_path):
                    name_base, ext = os.path.splitext(asset_name)
                    asset_path = os.path.join(assets_dir, f"{name_base}_{baixados}{ext}")

                with open(asset_path, "wb") as f:
                    f.write(data)

                arquivos.append(f"assets/{os.path.basename(asset_path)} ({_human_size(len(data))})")
                baixados += 1
            except Exception:
                pass  # Ignorar assets que falharam

        # 4. Salvar lista de arquivos
        manifest = os.path.join(site_dir, "_manifest.txt")
        with open(manifest, "w", encoding="utf-8") as f:
            f.write(f"Site: {url}\n")
            f.write(f"Clonado em: {time.strftime('%d/%m/%Y %H:%M:%S')}\n")
            f.write(f"Total: {len(arquivos)} arquivos\n\n")
            for arq in arquivos:
                f.write(f"  - {arq}\n")

        return json.dumps({
            "success": True,
            "message": f"Site clonado com sucesso!",
            "url": url,
            "destino": site_dir,
            "arquivos_total": len(arquivos),
            "html_tamanho": _human_size(len(html)),
            "assets_baixados": baixados,
            "arquivos": arquivos[:15],  # primeiros 15
        }, ensure_ascii=False)

    except Exception as e:
        return json.dumps({"success": False, "error": f"Erro ao clonar site: {str(e)}"}, ensure_ascii=False)


def baixar_arquivo(url: str, destino: str = "") -> str:
    try:
        if not online.is_online:
            return "Sem acesso a internet para baixar arquivo."
        response = requests.get(url, timeout=60, stream=True)
        if response.status_code != 200:
            return f"Erro HTTP {response.status_code} ao baixar {url}"
        if not destino:
            nome = url.split("/")[-1].split("?")[0] or "download"
            destino = os.path.join(os.getcwd(), nome)
        destino = _normalize_path(destino)
        os.makedirs(os.path.dirname(destino) or ".", exist_ok=True)
        with open(destino, "wb") as f:
            for chunk in response.iter_content(chunk_size=8192):
                if chunk:
                    f.write(chunk)
        tamanho = os.path.getsize(destino)
        return f"Arquivo baixado: {destino} ({_human_size(tamanho)})"
    except Exception as e:
        return f"Erro ao baixar arquivo: {e}"


TOOL_ZIP = {
    "name": "zipar",
    "description": "Compacta arquivos ou pastas em um arquivo ZIP. Parametro 'origem' obrigatorio (arquivo ou pasta). Parametro 'destino' obrigatorio (caminho do .zip). Opcional 'compress_level' (0-9, padrao 6).",
    "parameters": {
        "type": "object",
        "properties": {
            "origem": {"type": "string", "description": "Caminho do arquivo ou pasta a compactar. Ex: C:\\Users\\SeuNome\\projeto"},
            "destino": {"type": "string", "description": "Caminho COMPLETO do arquivo ZIP a criar. Ex: C:\\Users\\SeuNome\\projeto.zip"},
            "compress_level": {"type": "integer", "description": "Nivel de compressao (0=rapido, 9=maximo). Padrao 6."},
        },
        "required": ["origem", "destino"],
    },
}


def zipar(origem: str, destino: str, compress_level: int = 6) -> str:
    import zipfile
    try:
        origem = _normalize_path(origem)
        destino = _normalize_path(destino)
        if not os.path.exists(origem):
            return f"Origem nao encontrada: {origem}"
        os.makedirs(os.path.dirname(destino) or ".", exist_ok=True)
        compression = zipfile.ZIP_DEFLATED if compress_level > 0 else zipfile.ZIP_STORED
        with zipfile.ZipFile(destino, "w", compression, compresslevel=max(compress_level, 0)) as zf:
            if os.path.isfile(origem):
                zf.write(origem, os.path.basename(origem))
            else:
                for root, dirs, files in os.walk(origem):
                    for file in files:
                        filepath = os.path.join(root, file)
                        arcname = os.path.relpath(filepath, os.path.dirname(origem))
                        zf.write(filepath, arcname)
        tamanho = _human_size(os.path.getsize(destino))
        return f"Arquivo ZIP criado: {destino} ({tamanho})"
    except Exception as e:
        return f"Erro ao compactar: {e}"


TOOL_UNZIP = {
    "name": "descompactar",
    "description": "Extrai um arquivo ZIP para uma pasta. Parametro 'origem' obrigatorio (caminho do .zip). Parametro 'destino' obrigatorio (pasta de destino). Opcional 'password' para ZIPs protegidos.",
    "parameters": {
        "type": "object",
        "properties": {
            "origem": {"type": "string", "description": "Caminho COMPLETO do arquivo ZIP. Ex: C:\\Users\\SeuNome\\projeto.zip"},
            "destino": {"type": "string", "description": "Pasta onde extrair os arquivos. Ex: C:\\Users\\SeuNome\\extraido"},
        },
        "required": ["origem", "destino"],
    },
}


def descompactar(origem: str, destino: str) -> str:
    import zipfile
    try:
        origem = _normalize_path(origem)
        destino = _normalize_path(destino)
        if not os.path.exists(origem):
            return f"Arquivo ZIP nao encontrado: {origem}"
        os.makedirs(destino, exist_ok=True)
        with zipfile.ZipFile(origem, "r") as zf:
            zf.extractall(destino)
            total = len(zf.namelist())
        return f"Arquivos extraidos: {total} arquivos em {destino}"
    except zipfile.BadZipFile:
        return "Erro: arquivo ZIP invalido ou corrompido."
    except Exception as e:
        return f"Erro ao extrair ZIP: {e}"


TOOL_REPLACE = {
    "name": "substituir_no_arquivo",
    "description": "Busca e substitui texto em um arquivo. Parametros 'path', 'busca' e 'substituicao' obrigatorios. Opcional 'regex' (True/False) para usar expressao regular.",
    "parameters": {
        "type": "object",
        "properties": {
            "path": {"type": "string", "description": "Caminho COMPLETO do arquivo. Ex: C:\\Users\\SeuNome\\arquivo.txt"},
            "busca": {"type": "string", "description": "Texto ou expressao regular a buscar"},
            "substituicao": {"type": "string", "description": "Texto de substituicao"},
            "regex": {"type": "boolean", "description": "Se True, 'busca' e interpretado como regex. Padrao False."},
        },
        "required": ["path", "busca", "substituicao"],
    },
}


def substituir_no_arquivo(path: str, busca: str, substituicao: str, regex: bool = False) -> str:
    try:
        path = _normalize_path(path)
        if not os.path.exists(path):
            return f"Arquivo nao encontrado: {path}"
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            conteudo = f.read()
        if regex:
            novo = re.sub(busca, substituicao, conteudo)
            ocorrencias = len(re.findall(busca, conteudo))
        else:
            novo = conteudo.replace(busca, substituicao)
            ocorrencias = conteudo.count(busca)
        if ocorrencias == 0:
            return f"Texto '{busca}' nao encontrado em {path}"
        with open(path, "w", encoding="utf-8") as f:
            f.write(novo)
        return f"Substituidas {ocorrencias} ocorrencia(s) em {path}"
    except Exception as e:
        return f"Erro ao substituir: {e}"


# ─── DELEGATION SYSTEM (Based on Microsoft, Hermes Agent, Devin, OpenAI Patterns) ────
#
# Research findings applied:
# - Microsoft: Single response principle (subagents never reply to user)
# - Hermes Agent: toolsets, fresh context, parallel batching
# - Devin: Long-horizon planning, sandboxed environments
# - OpenAI: JSON Schema tool definitions, parallel tool calls
# - Industry: Supervisor pattern, message passing, context slicing

# ─── TOOLSET DEFINITIONS (Hermes Agent Pattern) ────────────────
_TOOLSETS = {
    "code": ["run_python", "executar_comando", "criar_pasta", "criar_arquivo", "escrever_arquivo",
             "adicionar_arquivo", "ler_arquivo", "listar_diretorio", "copiar", "mover", "existe"],
    "file": ["criar_pasta", "criar_arquivo", "escrever_arquivo", "adicionar_arquivo", "ler_arquivo",
             "listar_diretorio", "copiar", "mover", "apagar", "existe", "info_arquivo", "arvore",
             "zipar", "descompactar", "baixar_arquivo", "substituir_no_arquivo"],
    "web": ["pesquisar_web", "obter_noticias", "obter_wikipedia", "obter_github"],
    "full": ["run_python", "executar_comando", "criar_pasta", "criar_arquivo", "escrever_arquivo",
             "adicionar_arquivo", "ler_arquivo", "listar_diretorio", "copiar", "mover", "apagar",
             "pesquisar_web", "obter_noticias", "obter_wikipedia", "obter_github",
             "zipar", "descompactar", "baixar_arquivo", "substituir_no_arquivo"],
    "data": ["run_python", "executar_comando", "criar_pasta", "criar_arquivo", "escrever_arquivo",
             "ler_arquivo", "listar_diretorio", "calcular"],
    "devops": ["run_python", "executar_comando", "criar_pasta", "criar_arquivo", "escrever_arquivo",
               "ler_arquivo", "listar_diretorio", "copiar", "mover"],
}

# ─── AGENT TYPE DEFINITIONS (Refined Prompts) ─────────────────
# Based on Microsoft pattern: "always tell subagents they're subagents"
# Based on Hermes: "fresh context, zero knowledge of parent"

_AGENT_CONFIGS = {
    "coder": {
        "role": "programador",
        "toolset": "code",
        "prompt": """Voce e um SUB-AGENTE especialista em programacao.
NUNCA responda ao usuario diretamente. Seu trabalho e produzir codigo e entregar ao agente pai.
Use as ferramentas de sistema de arquivos para criar pastas e arquivos.
Escreva codigo completo, funcional, bem documentado e seguindo boas praticas.
Seu output deve ser um RELATORIO do que foi feito, nao uma resposta ao usuario.""",
    },
    "researcher": {
        "role": "pesquisador",
        "toolset": "web",
        "prompt": """Voce e um SUB-AGENTE pesquisador.
NUNCA responda ao usuario diretamente. Seu trabalho e pesquisar e entregar informacoes ao agente pai.
Use web_search e ferramentas de informacao para coletar dados.
Compile informacoes de forma estruturada e objetiva.
Seu output deve ser um RELATORIO de pesquisas, nao uma resposta ao usuario.""",
    },
    "designer": {
        "role": "designer",
        "toolset": "file",
        "prompt": """Voce e um SUB-AGENTE designer UI/UX.
NUNCA responda ao usuario diretamente. Seu trabalho e criar layouts e componentes visuais.
Crie arquivos HTML, CSS, componentes React, Tailwind, estilos.
Foque em design moderno, responsivo e acessivel.
Seu output deve ser um RELATORIO dos arquivos criados, nao uma resposta ao usuario.""",
    },
    "writer": {
        "role": "escritor",
        "toolset": "file",
        "prompt": """Voce e um SUB-AGENTE escritor tecnico.
NUNCA responda ao usuario diretamente. Seu trabalho e escrever documentacao e conteudo.
Escreva README, docs, artigos, tutoriais em portugues brasileiro.
Seu output deve ser um RELATORIO do que foi escrito, nao uma resposta ao usuario.""",
    },
    "devops": {
        "role": "devops",
        "toolset": "devops",
        "prompt": """Voce e um SUB-AGENTE DevOps.
NUNCA responda ao usuario diretamente. Seu trabalho e configurar infraestrutura.
Crie Dockerfiles, docker-compose, scripts de deploy, CI/CD, configs de servidor.
Seu output deve ser um RELATORIO da configuracao feita, nao uma resposta ao usuario.""",
    },
    "data": {
        "role": "engenheiro de dados",
        "toolset": "data",
        "prompt": """Voce e um SUB-AGENTE de dados.
NUNCA responda ao usuario diretamente. Seu trabalho e criar estruturas de dados.
Crie schemas de banco de dados, migracoes, APIs de dados, modelos.
Seu output deve ser um RELATORIO das estruturas criadas, nao uma resposta ao usuario.""",
    },
    "fullstack": {
        "role": "desenvolvedor full-stack",
        "toolset": "full",
        "prompt": """Voce e um SUB-AGENTE full-stack.
NUNCA responda ao usuario diretamente. Seu trabalho e desenvolver backend e frontend.
Crie APIs, paginas, componentes, configuracoes, bancos de dados.
Seu output deve ser um RELATORIO do que foi desenvolvido, nao uma resposta ao usuario.""",
    },
    "qa": {
        "role": "analista de qualidade",
        "toolset": "code",
        "prompt": """Voce e um SUB-AGENTE de QA (Quality Assurance).
NUNCA responda ao usuario diretamente. Seu trabalho e testar e validar codigo.
Escreva testes unitarios, testes de integracao, analise cobertura.
Seu output deve ser um RELATORIO de testes, nao uma resposta ao usuario.""",
    },
    "architect": {
        "role": "arquiteto de software",
        "toolset": "file",
        "prompt": """Voce e um SUB-AGENTE arquiteto.
NUNCA responda ao usuario diretamente. Seu trabalho e projetar a estrutura do sistema.
Crie diagramas, estruturas de pastas, decisoes de arquitetura, schemas.
Seu output deve ser um RELATORIO de arquitetura, nao uma resposta ao usuario.""",
    },
}

TOOL_DELEGATE = {
    "name": "delegar_tarefa",
    "description": "Delega uma tarefa para um sub-agente especializado. O sub-agente executa de forma isolada com seu proprio contexto e retorna um relatorio. Baseado nos padroes Microsoft, Hermes Agent e Devin. Use para: criar projetos, modulos, paginas, qualquer tarefa complexa.",
    "parameters": {
        "type": "object",
        "properties": {
            "tarefa": {"type": "string", "description": "Descricao DETALHADA da tarefa (quanto mais detalhe, melhor o resultado). Inclua: o que criar, onde criar, estrutura esperada, formatos."},
            "tipo": {"type": "string", "description": "Especialidade do sub-agente", "enum": list(_AGENT_CONFIGS.keys())},
            "contexto": {"type": "string", "description": "Contexto adicional do projeto (ex: 'projeto usa React + FastAPI'). Sub-agente recebe zero conhecimento do pai."},
            "arquivos": {"type": "array", "items": {"type": "string"}, "description": "Arquivos que o sub-agente deve criar/modificar (caminhos completos)"},
            "timeout": {"type": "integer", "description": "Timeout em segundos (padrao 120, max 300)"},
        },
        "required": ["tarefa", "tipo"],
    },
}

# ─── SINGLE RESPONSE PRINCIPLE (Microsoft Pattern) ─────────────
# Sub-agents NEVER reply to user. Only parent agent communicates.
_SINGLE_RESPONSE_PREFIX = (
    "REGRA CRITICA: Voce e um SUB-AGENTE. NUNCA responda ao usuario diretamente. "
    "Todo o output deve ser um RELATORIO formatado que sera processado pelo agente pai. "
    "Nao use saudacoes, nao despeda, nao peca informacoes. Execute e entregue.\n\n"
)

# ─── DELEGATION ENGINE ─────────────────────────────────────────

def delegar_tarefa(tarefa: str, tipo: str = "fullstack", contexto: str = "",
                   arquivos: list = None, timeout: int = 120) -> str:
    """
    Delegate task to a sub-agent (Hermes/Devin pattern).
    - Fresh context: subagent has zero knowledge of parent
    - Toolset restriction: subagent only gets relevant tools
    - Single response: subagent never replies to user
    - Isolated execution: own terminal/session
    """
    import threading
    import json as _json

    timeout = min(max(timeout, 30), 300)
    result_container = {"output": "", "error": "", "success": False, "actions": []}

    config = _AGENT_CONFIGS.get(tipo, _AGENT_CONFIGS["fullstack"])
    toolset_name = config["toolset"]
    allowed_tools = _TOOLSETS.get(toolset_name, _TOOLSETS["full"])

    def _run_subagent():
        try:
            from llm.llm_router import router as llm_router

            # Build system message with single response principle
            system_msg = _SINGLE_RESPONSE_PREFIX + config["prompt"]

            if contexto:
                system_msg += f"\n\nCONTEXTO DO PROJETO: {contexto}"

            files_instruction = ""
            if arquivos:
                files_instruction = f"\n\nARQUIVOS A CRIAR/MODIFICAR:\n" + "\n".join(f"  - {f}" for f in arquivos)

            # List available tools for this toolset
            from tools.tools import TOOLS
            tool_descriptions = []
            for tool_name in allowed_tools:
                if tool_name in TOOLS:
                    schema = TOOLS[tool_name]["schema"]
                    tool_descriptions.append(f"  - {tool_name}: {schema.get('description', '')[:80]}")

            system_msg += f"""
FERRAMENTAS DISPONIVEIS (use apenas estas):
{chr(10).join(tool_descriptions)}{files_instruction}

INSTRUCOES DE EXECUCAO:
1. Analise a tarefa e crie um plano passo-a-passo
2. Execute cada passo usando as ferramentas
3. Crie pastas e arquivos conforme necessario
4. Ao final, gere um RELATORIO formatado com:
   - Resumo do que foi feito
   - Lista de arquivos criados/modificados
   - Proximos passos (se houver)
5. NUNCA responda diretamente ao usuario"""

            messages = [
                {"role": "system", "content": system_msg},
                {"role": "user", "content": f"TAREFA A EXECUTAR:\n{tarefa}"},
            ]

            # Get tools schema filtered by toolset
            from tools.tools import get_tools_schema
            all_schemas = get_tools_schema()
            tools = [s for s in all_schemas if s.get("name") in allowed_tools]

            # Call LLM with tools (Hermes pattern: fresh context)
            result = llm_router.chat_with_tools(
                messages=messages,
                tools=tools,
                max_tokens=4096,
                temperature=0.2,  # Lower temp for more deterministic execution
            )

            content = result.get("content", "")
            tool_calls = result.get("tool_calls", [])

            # Execute tool calls sequentially (subagent context)
            if tool_calls:
                from tools.tools import call_tool
                for tc in tool_calls[:30]:  # Max 30 tool calls per subagent
                    fn_name = tc.get("function", {}).get("name", "")
                    try:
                        fn_args = _json.loads(tc.get("function", {}).get("arguments", "{}"))
                    except Exception:
                        fn_args = {}

                    tool_result = call_tool(fn_name, fn_args)
                    result_container["actions"].append({
                        "tool": fn_name,
                        "args": fn_args,
                        "result": str(tool_result)[:200],
                    })

            # Build output report
            output = content or ""
            if result_container["actions"]:
                actions_summary = "\n".join(
                    f"  [{a['tool']}] {a['result'][:100]}"
                    for a in result_container["actions"][:15]
                )
                output += f"\n\n--- Acoes executadas ({len(result_container['actions'])}) ---\n{actions_summary}"

            result_container["output"] = output or "(sub-agente concluiu sem output detalhado)"
            result_container["success"] = True

        except Exception as e:
            result_container["error"] = str(e)
            result_container["output"] = f"ERRO no sub-agente: {e}"

    thread = threading.Thread(target=_run_subagent, daemon=True)
    thread.start()
    thread.join(timeout=timeout)

    if result_container["error"]:
        return f"ERRO: {result_container['error']}"
    return result_container["output"] or "(timeout ou sem resultado)"


TOOL_MULTI_DELEGATE = {
    "name": "delegar_multiplas",
    "description": "Delega multiplas tarefas em PARALELO para varios sub-agentes (padrao Hermes Agent: 3 concorrentes). Ideal para projetos com multiplas partes. Cada sub-agente executa isoladamente e retorna relatorio.",
    "parameters": {
        "type": "object",
        "properties": {
            "tarefas": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "tarefa": {"type": "string", "description": "Descricao detalhada da tarefa"},
                        "tipo": {"type": "string", "enum": list(_AGENT_CONFIGS.keys()), "description": "Tipo do sub-agente"},
                        "contexto": {"type": "string", "description": "Contexto do projeto"},
                        "arquivos": {"type": "array", "items": {"type": "string"}},
                    },
                    "required": ["tarefa", "tipo"],
                },
                "description": "Lista de tarefas a delegar em paralelo (max 8 recomendado)",
            },
            "max_concorrentes": {"type": "integer", "description": "Max sub-agentes simultaneos (padrao 3, max 8)"},
        },
        "required": ["tarefas"],
    },
}


def delegar_multiplas(tarefas: list, max_concorrentes: int = 3) -> str:
    """
    Delegate multiple tasks in parallel (Hermes Agent pattern).
    - Default 3 concurrent subagents
    - Each subagent gets fresh context
    - Results collected and merged
    """
    import threading
    from concurrent.futures import ThreadPoolExecutor, as_completed

    max_concorrentes = min(max(max_concorrentes, 1), 8)
    results = [None] * len(tarefas)

    def _delegate_one(idx, task_info):
        t = task_info.get("tarefa", "")
        tp = task_info.get("tipo", "fullstack")
        ctx = task_info.get("contexto", "")
        arq = task_info.get("arquivos", [])
        results[idx] = delegar_tarefa(t, tp, ctx, arq)

    # Execute in parallel batches (Hermes pattern)
    with ThreadPoolExecutor(max_workers=max_concorrentes) as executor:
        futures = {}
        for i, task in enumerate(tarefas):
            future = executor.submit(_delegate_one, i, task)
            futures[future] = i

        for future in as_completed(futures, timeout=300):
            try:
                future.result()
            except Exception:
                idx = futures[future]
                results[idx] = f"ERRO: timeout ou falha no sub-agente {idx + 1}"

    # Build consolidated report (Single Response Principle)
    output_parts = []
    total_actions = 0
    for i, (task, result) in enumerate(zip(tarefas, results)):
        status = "OK" if result and "ERRO" not in result else "FALHOU"
        agent_type = task.get("tipo", "?")
        output_parts.append(
            f"{'='*60}\n"
            f"SUB-AGENTE {i+1} [{agent_type}] - {status}\n"
            f"{'='*60}\n"
            f"{result or '(timeout)'}\n"
        )

    summary = (
        f"RESUMO DA DELEGACAO: {len(tarefas)} tarefas executadas "
        f"({max_concorrentes} concorrentes)\n"
        f"{'='*60}\n\n"
    )

    return summary + "\n".join(output_parts)


# ─── AUTO-PLAN TOOL (Orchestrator Pattern) ─────────────────────

TOOL_AUTO_PLAN = {
    "name": "auto_plano",
    "description": "Analisa um pedido complexo e cria um plano automatico de delegacao com tarefas separadas. Use ANTES de delegar_multiplas para planejar a execucao. Retorna plano estruturado pronto para delegar.",
    "parameters": {
        "type": "object",
        "properties": {
            "pedido": {"type": "string", "description": "Pedido completo do usuario"},
            "projeto": {"type": "string", "description": "Nome do projeto (para criacao de pasta)"},
        },
        "required": ["pedido"],
    },
}


def auto_plano(pedido: str, projeto: str = "projeto") -> str:
    """
    Auto-generate delegation plan (Supervisor pattern).
    Analyzes request and creates structured task breakdown.
    """
    import threading
    result_container = {"output": ""}

    def _plan():
        try:
            from llm.llm_router import router as llm_router

            system_msg = """Voce e um ORQUESTRADOR de agentes AI.
Analise o pedido do usuario e crie um PLANO DE DELEGACAO.

RETORNE APENAS JSON valido com este formato:
{
  "projeto": "nome-do-projeto",
  "pasta_raiz": "caminho/da/pasta",
  "tarefas": [
    {
      "tarefa": "descricao detalhada da tarefa",
      "tipo": "coder|designer|writer|devops|data|fullstack|researcher|qa|architect",
      "contexto": "contexto relevante para o sub-agente",
      "arquivos": ["caminho/arquivo1.py", "caminho/arquivo2.ts"],
      "ordem": 1,
      "depende_de": []
    }
  ],
  "resumo": "Resumo executivo do plano"
}

REGRAS:
- Cada tarefa deve ser ATOMICA (um sub-agente executa)
- Arquivos devem ter caminhos COMPLETOS
- Tipos: coder(codigo), designer(UI), writer(docs), devops(infra), data(banco), fullstack(tudo), qa(testes), architect(estrutura)
- Max 8 tarefas por plano
- Dependencias devem referenciar ordem de outras tarefas"""

            messages = [
                {"role": "system", "content": system_msg},
                {"role": "user", "content": f"PEDIDO: {pedido}\n\nCrie o plano de delegacao."},
            ]

            result = llm_router.chat_with_tools(
                messages=messages,
                tools=None,
                max_tokens=2048,
                temperature=0.2,
            )

            content = result.get("content", "")
            # Try to extract JSON from response
            import json as _json
            import re
            json_match = re.search(r'\{[\s\S]*\}', content)
            if json_match:
                plan = _json.loads(json_match.group())
                result_container["output"] = _json.dumps(plan, ensure_ascii=False, indent=2)
            else:
                result_container["output"] = content

        except Exception as e:
            result_container["output"] = f"ERRO ao gerar plano: {e}"

    thread = threading.Thread(target=_plan, daemon=True)
    thread.start()
    thread.join(timeout=30)

    return result_container["output"] or "(timeout ao gerar plano)"


# ─── Photo Editor Tools ──────────────────────────────────

TOOL_PHOTO_EDIT = {
    "name": "editar_foto",
    "description": "Edita fotos com IA: 20+ operacoes de edicao profissional. Para foto colagem (compor pessoa em cena), use 'foto_colagem'. Para colagem de varias fotos, use 'criar_colagem'. Para trocar fundo, use 'trocar_fundo'.",
    "parameters": {
        "type": "object",
        "properties": {
            "image_path": {"type": "string", "description": "Caminho completo da imagem (para operacoes que usam uma imagem)"},
            "operacao": {"type": "string", "enum": [
                "remover_fundo", "aumentar_resolucao", "melhorar_qualidade",
                "aplicar_filtro", "remover_objeto", "remover_marca_dagua",
                "remover_texto", "ajustar", "detectar_nsfw", "inserir_pessoa",
                "foto_colagem", "criar_colagem", "trocar_fundo",
                "retoque_beleza", "cor_seletiva", "desfoque_lente",
                "dupla_exposicao", "gradacao_cor", "transferencia_estilo",
                "corrigir_perspectiva", "status"
            ], "description": "Operacao de edicao"},
            "method": {"type": "string", "description": "Metodo para remocao de fundo: auto, rembg, grabcut"},
            "scale": {"type": "integer", "description": "Fator de escala (2-4) ou proporcao do personagem"},
            "face_enhance": {"type": "boolean", "description": "Ativar melhoria facial com GFPGAN"},
            "preset": {"type": "string", "description": "Preset: filtro (15 opcoes) ou gradacao (10 opcoes) ou template colagem"},
            "brightness": {"type": "number", "description": "Brilho (0.5-2.0, padrao 1.0)"},
            "contrast": {"type": "number", "description": "Contraste (0.5-2.0, padrao 1.0)"},
            "saturation": {"type": "number", "description": "Saturacao (0.0-3.0, padrao 1.0)"},
            "temperature": {"type": "number", "description": "Temperatura de cor (-1.0 a 1.0)"},
            "sharpness": {"type": "number", "description": "Nitidez (0.5-3.0, padrao 1.0)"},
            "mask_path": {"type": "string", "description": "Caminho da mascara para remover_objeto"},
            "scene_path": {"type": "string", "description": "Caminho da cena/fundo para inserir_pessoa, foto_colagem, trocar_fundo"},
            "person_path": {"type": "string", "description": "Caminho da pessoa para inserir_pessoa/foto_colagem"},
            "background_path": {"type": "string", "description": "Caminho da imagem de fundo para trocar_fundo"},
            "background_color": {"type": "string", "description": "Cor do fundo (hex: #FFFFFF) para trocar_fundo"},
            "overlay_path": {"type": "string", "description": "Caminho da imagem sobreposta para dupla_exposicao"},
            "style_path": {"type": "string", "description": "Caminho da imagem de estilo para transferencia_estilo"},
            "blend_mode": {"type": "string", "description": "Modo de mesclagem: screen, multiply, overlay, soft_light, hard_light, difference, add"},
            "opacity": {"type": "number", "description": "Opacidade (0.0-1.0) para dupla_exposicao"},
            "image_paths": {"type": "array", "description": "Lista de caminhos de imagens para criar_colagem"},
            "template": {"type": "string", "description": "Template de colagem: 2x1, 1x2, 2x2, 3x1, 1x3, 3x2, 2x3, 3x3, 4x4, big_left, big_right, big_top, big_bottom"},
            "output_size": {"type": "string", "description": "Tamanho da colagem em pixels (ex: 2048x2048)"},
            "spacing": {"type": "integer", "description": "Espacamento entre fotos na colagem (px)"},
            "border_radius": {"type": "integer", "description": "Raio das bordas arredondadas (px)"},
            "border_color": {"type": "string", "description": "Cor da borda (hex: #FFFFFF)"},
            "target_color": {"type": "string", "description": "Cor alvo para cor_seletiva: red, blue, green, yellow, orange, purple, pink, cyan, white, black, skin"},
            "correction_type": {"type": "string", "description": "Tipo de correcao de perspectiva: auto, manual, vertical, horizontal"},
            "blur_strength": {"type": "integer", "description": "Intensidade do desfoque (1-50)"},
            "blur_type": {"type": "string", "description": "Tipo de desfoque: gaussian, lens"},
            "skin_smooth": {"type": "number", "description": "Suavizacao de pele (0.0-1.0)"},
            "teeth_whiten": {"type": "number", "description": "Clareamento dental (0.0-1.0)"},
            "red_eye": {"type": "boolean", "description": "Remover olhos vermelhos"},
            "blemish": {"type": "boolean", "description": "Remover imperfeicoes"},
            "color_match": {"type": "boolean", "description": "Correspondencia de cores para foto_colagem"},
            "edge_feather": {"type": "integer", "description": "Suavizacao de bordas (px)"},
            "shadow_intensity": {"type": "number", "description": "Intensidade da sombra (0.0-1.0)"},
            "reflection": {"type": "boolean", "description": "Adicionar reflexo"},
            "regions": {"type": "array", "description": "Regioes [[x1,y1,x2,y2],...] para remover_texto ou src_points"},
        },
        "required": ["image_path", "operacao"],
    },
}


def photo_edit_action(image_path: str, operacao: str, **kwargs) -> str:
    try:
        if operacao == "remover_fundo":
            result = photo_editor.remove_background(image_path, method=kwargs.get("method", "auto"))
        elif operacao == "aumentar_resolucao":
            result = photo_editor.upscale(image_path, scale=kwargs.get("scale", 4), face_enhance=kwargs.get("face_enhance", False))
        elif operacao == "melhorar_qualidade":
            result = photo_editor.enhance_quality(image_path, sharpness=kwargs.get("sharpness", 1.5), contrast=kwargs.get("contrast", 1.2))
        elif operacao == "aplicar_filtro":
            result = photo_editor.apply_filter(image_path, preset=kwargs.get("preset", "cinematic"))
        elif operacao == "remover_objeto":
            result = photo_editor.remove_object(image_path, mask_path=kwargs.get("mask_path"))
        elif operacao == "remover_marca_dagua":
            result = photo_editor.remove_watermark(image_path)
        elif operacao == "remover_texto":
            result = photo_editor.remove_text(image_path, regions=kwargs.get("regions"))
        elif operacao == "inserir_pessoa":
            result = photo_editor.insert_person(
                scene_path=kwargs.get("scene_path", image_path),
                person_path=kwargs.get("person_path", ""),
                position=None,
                scale=kwargs.get("scale", 1.0),
                auto_remove_bg=kwargs.get("face_enhance", True),
                shadow=True,
            )
        elif operacao == "foto_colagem":
            pos_str = kwargs.get("position")
            position = None
            if pos_str and isinstance(pos_str, str):
                parts = pos_str.split(",")
                if len(parts) == 2:
                    position = (int(parts[0]), int(parts[1]))
            result = photo_editor.foto_colagem(
                scene_path=kwargs.get("scene_path", image_path),
                person_path=kwargs.get("person_path", ""),
                position=position,
                scale=kwargs.get("scale", 1.0),
                auto_remove_bg=kwargs.get("face_enhance", True),
                color_match=kwargs.get("color_match", True),
                edge_feather=kwargs.get("edge_feather", 2),
                shadow_intensity=kwargs.get("shadow_intensity", 0.7),
                reflection=kwargs.get("reflection", False),
            )
        elif operacao == "criar_colagem":
            image_paths = kwargs.get("image_paths", [image_path] if image_path else [])
            if isinstance(image_paths, str):
                image_paths = [image_paths]
            output_size_str = kwargs.get("output_size", "2048x2048")
            ow, oh = 2048, 2048
            if "x" in str(output_size_str):
                parts = str(output_size_str).split("x")
                ow, oh = int(parts[0]), int(parts[1])
            result = photo_editor.criar_colagem(
                image_paths=image_paths,
                template=kwargs.get("template", "2x2"),
                output_size=(ow, oh),
                spacing=kwargs.get("spacing", 10),
                background_color=kwargs.get("background_color", "#FFFFFF"),
                border_radius=kwargs.get("border_radius", 0),
                border_color=kwargs.get("border_color"),
                border_width=kwargs.get("border_width", 2),
            )
        elif operacao == "trocar_fundo":
            result = photo_editor.trocar_fundo(
                image_path=image_path,
                background_path=kwargs.get("background_path"),
                background_color=kwargs.get("background_color"),
                method=kwargs.get("method", "auto"),
                blur_background=kwargs.get("blur_strength", 0),
            )
        elif operacao == "retoque_beleza":
            result = photo_editor.retoque_beleza(
                image_path=image_path,
                skin_smooth=kwargs.get("skin_smooth", 0.5),
                teeth_whiten=kwargs.get("teeth_whiten", 0.0),
                red_eye=kwargs.get("red_eye", False),
                blemish=kwargs.get("blemish", False),
                skin_tone=kwargs.get("temperature", 0.0),
                brightness_boost=kwargs.get("brightness", 0.0),
            )
        elif operacao == "cor_seletiva":
            result = photo_editor.cor_seletiva(
                image_path=image_path,
                target_color=kwargs.get("target_color", "red"),
                threshold=kwargs.get("sharpness", 30) or 30,
                keep_only=kwargs.get("face_enhance", True),
            )
        elif operacao == "desfoque_lente":
            result = photo_editor.desfoque_lente(
                image_path=image_path,
                blur_strength=kwargs.get("blur_strength", 15),
                blur_type=kwargs.get("blur_type", "gaussian"),
                vignette=kwargs.get("face_enhance", True),
            )
        elif operacao == "dupla_exposicao":
            result = photo_editor.dupla_exposicao(
                base_path=image_path,
                overlay_path=kwargs.get("overlay_path", ""),
                blend_mode=kwargs.get("blend_mode", "screen"),
                opacity=kwargs.get("opacity", 0.7),
                mask_path=kwargs.get("mask_path"),
            )
        elif operacao == "gradacao_cor":
            result = photo_editor.gradacao_cor(
                image_path=image_path,
                preset=kwargs.get("preset", "enhanced"),
                saturation_shift=kwargs.get("saturation", 0.0),
                temperature_shift=kwargs.get("temperature", 0.0),
                shadow_tint=kwargs.get("shadow_tint"),
                highlight_tint=kwargs.get("highlight_tint"),
            )
        elif operacao == "transferencia_estilo":
            result = photo_editor.transferencia_estilo(
                content_path=image_path,
                style_path=kwargs.get("style_path", ""),
                strength=kwargs.get("opacity", 0.5),
                preserve_color=kwargs.get("face_enhance", False),
            )
        elif operacao == "corrigir_perspectiva":
            result = photo_editor.corrigir_perspectiva(
                image_path=image_path,
                correction_type=kwargs.get("correction_type", "auto"),
                src_points=kwargs.get("regions"),
            )
        elif operacao == "ajustar":
            result = photo_editor.adjust(
                image_path,
                brightness=kwargs.get("brightness", 1.0),
                contrast=kwargs.get("contrast", 1.0),
                saturation=kwargs.get("saturation", 1.0),
                temperature=kwargs.get("temperature", 0.0),
                sharpness=kwargs.get("sharpness", 1.0),
            )
        elif operacao == "detectar_nsfw":
            result = photo_editor.detect_nsfw(image_path)
        elif operacao == "status":
            return json.dumps(photo_editor.get_status(), ensure_ascii=False)
        else:
            return f"Operacao '{operacao}' desconhecida. Use: remover_fundo, aumentar_resolucao, melhorar_qualidade, aplicar_filtro, remover_objeto, remover_marca_dagua, remover_texto, ajustar, detectar_nsfw, inserir_pessoa, foto_colagem, criar_colagem, trocar_fundo, retoque_beleza, cor_seletiva, desfoque_lente, dupla_exposicao, gradacao_cor, transferencia_estilo, corrigir_perspectiva, status"
        return json.dumps(result.to_dict(), ensure_ascii=False, default=str)
    except Exception as e:
        return f"Erro ao editar foto: {e}"


# ─── VolktraEditor / OpenCode Bridge Tool ──────────────────────────────────────

TOOL_VOLKTRA = {
    "name": "volktra",
    "description": "Integra MYTHOS AI com o VolktraEditor (Kit Mythos) e IAs gratuitas do OpenCode: status, biblioteca, perguntas ao editor e criação de vídeos.",
    "parameters": {
        "type": "object",
        "properties": {
            "acao": {
                "type": "string",
                "enum": ["status", "biblioteca", "perguntar", "criar_video"],
                "description": "status (serviços), biblioteca (modelos/ganchos/temas do Kit Mythos), perguntar (IA grátis), criar_video (cria projeto no editor)",
            },
            "prompt": {"type": "string", "description": "Pergunta ou descrição do vídeo desejado"},
            "titulo": {"type": "string", "description": "Título opcional do projeto de vídeo"},
            "modelo": {"type": "string", "description": "Modelo OpenCode gratuito (padrão: opencode/iceman-free)"},
            "origem": {"type": "string", "enum": ["opencode", "local"], "description": "Motor de IA para perguntar"},
        },
        "required": ["acao"],
    },
}


def volktra_action(acao: str, **kwargs) -> str:
    """Execute VolktraEditor / OpenCode bridge actions as a JSON string."""
    try:
        from core.volktra_bridge import volktra_bridge

        if acao == "status":
            result = volktra_bridge.status()
        elif acao == "biblioteca":
            result = volktra_bridge.get_library()
        elif acao == "perguntar":
            result = volktra_bridge.ask_editor_ai(
                kwargs.get("prompt", ""),
                kwargs.get("modelo", ""),
                kwargs.get("origem", "opencode"),
            )
        elif acao == "criar_video":
            result = volktra_bridge.create_video_from_prompt(kwargs.get("prompt", ""), kwargs.get("titulo", ""))
        else:
            return "Acao desconhecida. Use: status, biblioteca, perguntar, criar_video"
        return json.dumps(result, ensure_ascii=False, default=str)
    except Exception as e:
        return f"Erro na ponte VolktraEditor: {e}"


# ─── Fábrica Viral MYTHOS Tool ─────────────────────────────────────────────────

TOOL_VIDEO_FACTORY = {
    "name": "video_factory",
    "description": (
        "Fábrica Viral MYTHOS: cria roteiros virais com portão de revisão, renderiza MP4 local "
        "(Edge TTS + Kit Mythos + ffmpeg), gera legendas ASS/SRT/VTT, cortes, variantes, "
        "formatos faceless e pacotes de publicação por plataforma."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "acao": {
                "type": "string",
                "enum": ["status", "roteiro", "renderizar", "analisar", "faceless", "variantes", "exportar", "taste"],
            },
            "tema": {"type": "string", "description": "Tema ou título do vídeo"},
            "job_id": {"type": "string", "description": "ID da produção"},
            "texto": {"type": "string", "description": "Texto para análise de momento viral"},
            "formato": {"type": "string", "description": "Proporção 9:16, 16:9, 1:1 ou formato faceless"},
            "total": {"type": "integer", "description": "Quantidade de variantes (1-8)"},
        },
        "required": ["acao"],
    },
}


def video_factory_action(acao: str, **kwargs) -> str:
    """Execute Fábrica Viral MYTHOS actions as a JSON string."""
    try:
        from core.video_factory import video_factory

        if acao == "status":
            result = video_factory.status()
        elif acao == "taste":
            result = video_factory.atualizar_taste(kwargs) if kwargs else video_factory.obter_taste()
        elif acao == "roteiro":
            result = video_factory.criar_job(
                kwargs.get("tema", ""), kwargs.get("formato", "9:16"),
                usar_llm=bool(kwargs.get("usar_llm", True)),
            )
        elif acao == "renderizar":
            result = video_factory.aprovar_e_renderizar(str(kwargs.get("job_id", "")))
        elif acao == "analisar":
            result = video_factory.analisar_momentos(kwargs.get("texto", ""))
        elif acao == "faceless":
            result = video_factory.criar_job(
                kwargs.get("tema", ""), "9:16", usar_llm=False,
                estilo_faceless=kwargs.get("formato", "top-n"),
            )
        elif acao == "variantes":
            result = video_factory.gerar_variantes(str(kwargs.get("job_id", "")), int(kwargs.get("total", 3)))
        elif acao == "exportar":
            result = video_factory.exportar_pacote(str(kwargs.get("job_id", "")))
        else:
            return "Acao desconhecida. Use: status, taste, roteiro, renderizar, analisar, faceless, variantes, exportar"
        return json.dumps(result, ensure_ascii=False, default=str)
    except (ImportError, ValueError, RuntimeError, KeyError, TypeError) as exc:
        return f"Erro na Fábrica Viral MYTHOS: {exc}"


# ─── TOOLS Registry ──────────────────────────────────────

# ─── Asian AI Tools ──────────────────────────────────────

TOOL_ASIAN_AI = {
    "name": "asian_ai",
    "description": "Consulta modelos de IA Asiáticos (Chineses, Japoneses, Coreanos) clonados no projeto. Pesquisa, analisa e integra conhecimento de 30+ modelos Asian AI.",
    "parameters": {
        "type": "object",
        "properties": {
            "acao": {
                "type": "string",
                "enum": ["pesquisar", "listar", "estatisticas", "integrar", "cross_pollinate", "otimizar_idioma"],
                "description": "Acao: pesquisar (busca modelos), listar (lista por pais/capacidade), estatisticas (resumo), integrar (analisa repo), cross_pollinate (sugestoes de integracao), otimizar_idioma (dicas de multilingual)"
            },
            "pais": {"type": "string", "description": "Filtrar por pais: china, japan, korea"},
            "capacidade": {"type": "string", "description": "Filtrar por capacidade: reasoning, code, vision, multilingual, rag, agentic"},
            "query": {"type": "string", "description": "Termo de busca nos repos clonados"},
            "modelo": {"type": "string", "description": "Nome do modelo para integracao detalhada"},
            "idioma": {"type": "string", "description": "Idioma alvo para otimizacao: zh, ja, ko, multilingual"},
            "tecnica": {"type": "string", "description": "Tecnica para cross-pollination: hybrid, deepseek, moe, engram"},
        },
        "required": ["acao"],
    },
}


def asian_ai_action(acao: str, **kwargs) -> str:
    try:
        from core.asian_ai_integration import asian_ai, ASIAN_MODELS_REGISTRY

        if acao == "pesquisar":
            query = kwargs.get("query", "")
            country = kwargs.get("pais", "").lower()
            capability = kwargs.get("capacidade", "").lower()

            if query:
                models = asian_ai.search_repos(query)
                return json.dumps({"results": models[:20], "count": len(models)}, ensure_ascii=False)
            elif country:
                models = asian_ai.list_by_country(country)
            elif capability:
                models = asian_ai.list_by_capability(capability)
            else:
                models = asian_ai.list_all()

            result = []
            for m in models:
                result.append({
                    "name": m.name, "country": m.country, "vendor": m.vendor,
                    "parameters": m.parameters, "capabilities": m.capabilities,
                    "cloned": bool(m.repo_path and os.path.isdir(os.path.join("asian_ai", m.repo_path))),
                })
            return json.dumps({"models": result, "count": len(result)}, ensure_ascii=False)

        elif acao == "listar":
            country = kwargs.get("pais", "").lower()
            if country:
                models = asian_ai.list_by_country(country)
            else:
                models = asian_ai.list_all()
            return json.dumps(
                [{"name": m.name, "vendor": m.vendor, "params": m.parameters, "license": m.license_type}
                 for m in models], ensure_ascii=False
            )

        elif acao == "estatisticas":
            stats = asian_ai.get_repo_stats()
            return json.dumps(stats, ensure_ascii=False)

        elif acao == "integrar":
            model_name = kwargs.get("modelo", "")
            model = asian_ai.get_model(model_name)
            if not model:
                return json.dumps({"error": f"Modelo '{model_name}' nao encontrado"}, ensure_ascii=False)
            if not model.repo_path:
                return json.dumps({"note": f"{model_name}: apenas HuggingFace (sem codigo local)"}, ensure_ascii=False)
            return json.dumps({
                "name": model.name, "path": model.repo_path,
                "huggingface_id": model.huggingface_id, "github_url": model.github_url,
            }, ensure_ascii=False)

        elif acao == "cross_pollinate":
            from agents.asian_ai_agent import asian_ai_agent
            result = asian_ai_agent._cross_pollinate("", {"technique": kwargs.get("tecnica", "")})
            return json.dumps(result, ensure_ascii=False)

        elif acao == "otimizar_idioma":
            from agents.asian_ai_agent import asian_ai_agent
            result = asian_ai_agent._optimize_multilingual("", {"language": kwargs.get("idioma", "")})
            return json.dumps(result, ensure_ascii=False)

        return json.dumps({"error": f"Acao '{acao}' desconhecida"}, ensure_ascii=False)

    except Exception as e:
        logger.error("Asian AI tool error: %s", e)
        return json.dumps({"error": str(e)}, ensure_ascii=False)


# ─── Western AI Tools ──────────────────────────────────────

TOOL_WESTERN_AI = {
    "name": "western_ai",
    "description": "Consulta repositorios de IA ocidentais (USA, Russia, Ukraine, Canada, Europe). Pesquisa, analisa e integra conhecimento de LangChain, Ollama, PyTorch, TensorFlow, Mistral, FLUX, BLOOM, Cohere, NeMo, spaCy, scikit-learn.",
    "parameters": {
        "type": "object",
        "properties": {
            "acao": {
                "type": "string",
                "enum": ["pesquisar", "listar", "estatisticas", "integrar", "cross_pollinate", "framework_optimization", "local_inference"],
                "description": "Acao: pesquisar, listar, estatisticas, integrar, cross_pollinate, framework_optimization, local_inference"
            },
            "pais": {"type": "string", "description": "Filtrar por pais: usa, russia, ukraine, canada, europe"},
            "regiao": {"type": "string", "description": "Filtrar por regiao: asia, west"},
            "categoria": {"type": "string", "description": "Filtrar por categoria: llm, framework, image, audio, nlp, ml, agent, inference"},
            "repositorio": {"type": "string", "description": "Nome do repositorio para detalhes"},
            "tecnica": {"type": "string", "description": "Tecnica para cross-pollinate"},
            "framework": {"type": "string", "description": "Framework para otimizacao: pytorch, tensorflow, langchain, diffusers"},
            "model_type": {"type": "string", "description": "Tipo de modelo para inferencia local: llm, image, audio, nlp"},
        },
        "required": ["acao"],
    },
}


def western_ai_action(acao: str, **kwargs) -> str:
    try:
        from western_ai.western_ai_integration import get_western_ai_hub

        hub = get_western_ai_hub()

        if acao == "pesquisar":
            country = kwargs.get("pais", "").lower()
            category = kwargs.get("categoria", "").lower()
            query = kwargs.get("query", "")
            repos = hub.search_repos(query, country=country, category=category)
            result = [{"name": r.name, "country": r.country, "category": r.category,
                       "stars": r.stars, "license": r.license,
                       "description": (r.description or "")[:100]} for r in repos]
            return json.dumps({"repos": result, "count": len(result)}, ensure_ascii=False)

        elif acao == "listar":
            country = kwargs.get("pais", "").lower()
            repos = hub.get_by_country(country) if country else list(hub.repos.values())
            return json.dumps([{"name": r.name, "country": r.country, "category": r.category}
                               for r in repos], ensure_ascii=False)

        elif acao == "estatisticas":
            return json.dumps(hub.get_summary(), ensure_ascii=False)

        elif acao == "integrar":
            repo_name = kwargs.get("repositorio", "")
            repo = hub.repos.get(repo_name)
            if not repo:
                return json.dumps({"error": f"Repo '{repo_name}' nao encontrado"}, ensure_ascii=False)
            return json.dumps({"name": repo.name, "country": repo.country,
                               "path": str(repo.path), "category": repo.category}, ensure_ascii=False)

        elif acao == "cross_pollinate":
            from agents.western_ai_agent import western_ai_agent
            result = western_ai_agent.execute_task({
                "type": "cross_pollination",
                "params": {"source": kwargs.get("source", ""), "target": kwargs.get("target", "")}
            })
            return json.dumps(result, ensure_ascii=False)

        elif acao == "framework_optimization":
            from agents.western_ai_agent import western_ai_agent
            result = western_ai_agent.execute_task({
                "type": "framework_optimization",
                "params": {"framework": kwargs.get("framework", "")}
            })
            return json.dumps(result, ensure_ascii=False)

        elif acao == "local_inference":
            from agents.western_ai_agent import western_ai_agent
            result = western_ai_agent.execute_task({
                "type": "local_inference",
                "params": {"model_type": kwargs.get("model_type", "llm")}
            })
            return json.dumps(result, ensure_ascii=False)

        return json.dumps({"error": f"Acao '{acao}' desconhecida"}, ensure_ascii=False)

    except Exception as e:
        logger.error("Western AI tool error: %s", e)
        return json.dumps({"error": str(e)}, ensure_ascii=False)


# ─── Global AI Tools ──────────────────────────────────────

TOOL_GLOBAL_AI = {
    "name": "global_ai",
    "description": "Consulta repositorios de IA globais (USA, Russia, Ukraine, Canada, Europe, Asia). Pesquisa, analisa e integra conhecimento de todos os repos clonados.",
    "parameters": {
        "type": "object",
        "properties": {
            "acao": {
                "type": "string",
                "enum": ["pesquisar", "listar", "estatisticas", "integrar", "cross_pollinate", "speech"],
                "description": "Acao: pesquisar, listar, estatisticas, integrar, cross_pollinate, speech"
            },
            "pais": {"type": "string", "description": "Filtrar por pais: usa, russia, ukraine, canada, france, germany, china, japan, korea"},
            "regiao": {"type": "string", "description": "Filtrar por regiao: asia, west"},
            "categoria": {"type": "string", "description": "Filtrar por categoria: llm, vision, speech, agent, framework, etc"},
            "repositorio": {"type": "string", "description": "Nome do repositorio para detalhes"},
            "tecnica": {"type": "string", "description": "Tecnica para cross-pollinate"},
        },
        "required": ["acao"],
    },
}


def global_ai_action(acao: str, **kwargs) -> str:
    try:
        from core.global_ai_integration import global_ai

        if acao == "pesquisar":
            country = kwargs.get("pais", "").lower()
            region = kwargs.get("regiao", "").lower()
            category = kwargs.get("categoria", "").lower()
            if country:
                repos = global_ai.get_by_country(country)
            elif region:
                repos = global_ai.get_by_region(region)
            elif category:
                repos = global_ai.get_by_category(category)
            else:
                repos = global_ai.search_repos("", "", "", "")
            result = [{"name": r.name, "country": r.country, "region": r.region,
                       "category": r.category, "stars": r.stars,
                       "description": (r.description or "")[:100]} for r in repos]
            return json.dumps({"repos": result, "count": len(result)}, ensure_ascii=False)

        elif acao == "listar":
            country = kwargs.get("pais", "").lower()
            repos = global_ai.get_by_country(country) if country else list(global_ai.repos.values())
            return json.dumps([{"name": r.name, "country": r.country, "category": r.category}
                               for r in repos], ensure_ascii=False)

        elif acao == "estatisticas":
            return json.dumps(global_ai.get_summary(), ensure_ascii=False)

        elif acao == "integrar":
            repo_name = kwargs.get("repositorio", "")
            repo = global_ai.repos.get(repo_name)
            if not repo:
                return json.dumps({"error": f"Repo '{repo_name}' nao encontrado"}, ensure_ascii=False)
            return json.dumps({"name": repo.name, "country": repo.country,
                               "path": str(repo.path), "category": repo.category}, ensure_ascii=False)

        elif acao == "cross_pollinate":
            from agents.global_ai_agent import global_ai_agent
            result = global_ai_agent._cross_pollinate("", {"technique": kwargs.get("tecnica", "")})
            return json.dumps(result, ensure_ascii=False)

        elif acao == "speech":
            from agents.global_ai_agent import global_ai_agent
            result = global_ai_agent._speech_insights("", {})
            return json.dumps(result, ensure_ascii=False)

        return json.dumps({"error": f"Acao '{acao}' desconhecida"}, ensure_ascii=False)
    except Exception as e:
        logger.error("Global AI tool error: %s", e)
        return json.dumps({"error": str(e)}, ensure_ascii=False)


TOOL_AI_PHOTO = {
    "name": "ai_photo",
    "description": "Edita fotos usando linguagem natural com IA. Ex: 'deixe mais quente', 'remova o fundo e coloque um fundo de praia', 'aplique filtro vintage e aumente o contraste'.",
    "parameters": {
        "type": "object",
        "properties": {
            "image_path": {
                "type": "string",
                "description": "Caminho absoluto da imagem no disco (ex: C:\\Users\\...\\photo.jpg, D:\\fotos\\imagem.png)"
            },
            "prompt": {
                "type": "string",
                "description": "Descricao em linguagem natural do que fazer com a foto"
            }
        },
        "required": ["image_path", "prompt"],
    },
}


def ai_photo_action(image_path: str, prompt: str) -> str:
    """Execute AI-powered photo editing based on natural language prompt."""
    try:
        from tools.ai_photo_agent import ai_photo_agent
        result = ai_photo_agent.smart_edit(image_path, prompt)
        operations = result.get('plan', {}).get('operations', [])
        count = len(operations)
        if count:
            return json.dumps({
                "success": True,
                "message": f"{result.get('description', 'Edicao concluida')} ({count} operacoes)",
                "operations": operations,
            }, ensure_ascii=False)
        return json.dumps({"success": False, "message": "Nao foi possivel editar a foto"}, ensure_ascii=False)
    except Exception as e:
        logger.error("AI Photo tool error: %s", e)
        return json.dumps({"error": str(e)}, ensure_ascii=False)


TOOL_VIDEO_EDITOR = {
    "name": "criar_video",
    "description": "Cria videos a partir de fotos: slideshow, shorts (TikTok/Reels), montagens em grade. Usa moviepy + FFmpeg.",
    "parameters": {
        "type": "object",
        "properties": {
            "tipo": {
                "type": "string",
                "enum": ["slideshow", "short", "montagem"],
                "description": "Tipo de video: slideshow (transicoes entre fotos), short (vertical 9:16), montagem (grade de fotos)"
            },
            "image_paths": {
                "type": "array",
                "items": {"type": "string"},
                "description": "Lista de caminhos absolutos das fotos"
            },
            "duracao": {
                "type": "number",
                "description": "Duracao em segundos por imagem (padrao: 3)"
            },
            "texto": {
                "type": "string",
                "description": "Texto para overlay (apenas short)"
            },
            "layout": {
                "type": "string",
                "enum": ["grid_2x2", "grid_3x3", "grid_4x4"],
                "description": "Layout da montagem (apenas montagem)"
            },
        },
        "required": ["tipo", "image_paths"],
    },
}


def video_edit_action(tipo: str, image_paths: list, **kwargs) -> str:
    """Create videos from photos."""
    try:
        from tools.video_editor import video_editor
        duration = float(kwargs.get("duracao", 3.0))
        text = kwargs.get("texto", "")
        layout = kwargs.get("layout", "grid_2x2")
        import time
        ts = int(time.time())

        if tipo == "slideshow":
            result = video_editor.create_slideshow(image_paths, f"slideshow_{ts}.mp4", "fade", 0.5, duration)
        elif tipo == "short":
            result = video_editor.create_short(image_paths[0], text, f"short_{ts}.mp4", duration)
        elif tipo == "montagem":
            result = video_editor.create_montage(image_paths, layout, f"montagem_{ts}.mp4")
        else:
            return json.dumps({"error": f"Tipo desconhecido: {tipo}"}, ensure_ascii=False)

        if result.success:
            import os
            fname = os.path.basename(result.output_path)
            return json.dumps({
                "success": True,
                "message": result.message,
                "download_url": f"/api/video/download/{fname}",
                "duration": result.duration,
            }, ensure_ascii=False)
        return json.dumps({"error": result.message}, ensure_ascii=False)
    except Exception as e:
        logger.error("Video edit tool error: %s", e)
        return json.dumps({"error": str(e)}, ensure_ascii=False)


# ─── VISUAL RAG TOOL ──────────────────────────────────

TOOL_VISUAL_RAG = {
    "name": "visual_rag",
    "description": "Busca templates, presets, estilos visuais por similaridade semantica. Usa embeddings CLIP + keyword search.",
    "parameters": {
        "type": "object",
        "properties": {
            "query": {"type": "string", "description": "Descricao do que procura (ex: 'post instagram moderno azul')"},
            "tipo": {"type": "string", "enum": ["template", "preset", "style", "font", "all"],
                      "description": "Tipo de asset: template, preset, style, font, all"},
            "categoria": {"type": "string", "description": "Categoria: social_media, marketing, presentation, design, color_grading, filters"},
            "top_k": {"type": "integer", "description": "Numero de resultados (default 5)"},
        },
        "required": ["query"],
    },
}


def visual_rag_action(query: str, tipo: str = "all", categoria: str = "", top_k: int = 5) -> str:
    try:
        from tools.visual_rag import visual_rag, AssetType
        tipo_map = {"template": AssetType.TEMPLATE, "preset": AssetType.PRESET,
                     "style": AssetType.STYLE, "font": AssetType.FONT}
        asset_type = tipo_map.get(tipo)
        cat = categoria if categoria else None
        results = visual_rag.search(query, asset_type=asset_type, category=cat, top_k=top_k)
        output = [{"id": a.id, "name": a.name, "type": a.type.value,
                    "tags": a.tags, "description": a.description,
                    "category": a.category, "score": round(s, 3)}
                   for a, s in results]
        return json.dumps({"results": output, "count": len(output)}, ensure_ascii=False)
    except Exception as e:
        logger.error("Visual RAG tool error: %s", e)
        return json.dumps({"error": str(e)}, ensure_ascii=False)


# ─── PROJECT PIPELINE TOOL ───────────────────────────

TOOL_PROJECT_PIPELINE = {
    "name": "project_pipeline",
    "description": "Cria projetos de design completos automaticamente com IA. Gera layouts com templates, paletas, tipografia e composicao.",
    "parameters": {
        "type": "object",
        "properties": {
            "topic": {"type": "string", "description": "Tema do projeto (ex: 'Restaurante Italiano', 'Curso de Programacao')"},
            "project_type": {"type": "string",
                              "enum": ["social_post", "social_story", "banner", "presentation", "flyer",
                                       "logo", "thumbnail", "certificate", "business_card", "cover_photo",
                                       "poster", "collage", "invitation", "menu", "newsletter"],
                              "description": "Tipo de projeto"},
            "style": {"type": "string", "enum": ["moderno", "minimalista", "vintage", "colorido", "elegante", "tech", "nature"],
                       "description": "Estilo visual"},
            "elements": {"type": "string", "description": "Elementos adicionais (ex: 'com foto de comida, precos e contato')"},
        },
        "required": ["topic", "project_type"],
    },
}


def project_pipeline_action(topic: str, project_type: str = "social_post", style: str = "moderno", elements: str = "") -> str:
    try:
        from tools.project_pipeline import project_pipeline, ProjectType
        pt_map = {pt.value: pt for pt in ProjectType}
        ptype = pt_map.get(project_type, ProjectType.SOCIAL_POST)
        plan = project_pipeline.plan_project(ptype, topic, style, elements)
        result = project_pipeline.execute_plan(plan)
        return json.dumps(result, ensure_ascii=False)
    except Exception as e:
        logger.error("Project pipeline tool error: %s", e)
        return json.dumps({"error": str(e)}, ensure_ascii=False)


# ─── GPU BATCH PROCESSOR TOOL ────────────────────────

TOOL_GPU_BATCH = {
    "name": "gpu_batch_process",
    "description": "Processa imagens/videos em lote com aceleracao GPU/CUDA. Suporta batch de ate 100+ imagens simultaneamente.",
    "parameters": {
        "type": "object",
        "properties": {
            "files": {"type": "string", "description": "Lista de caminhos separados por virgula ou padrao glob (ex: 'C:/fotos/*.jpg')"},
            "operation": {"type": "string",
                           "enum": ["enhance", "upscale", "denoise", "sharpen", "resize", "convert"],
                           "description": "Operacao a aplicar em lote"},
            "params_json": {"type": "string", "description": "Parametros adicionais em JSON (ex: '{\"scale\": 2}')"},
        },
        "required": ["files", "operation"],
    },
}


def gpu_batch_action(files: str, operation: str, params_json: str = "{}") -> str:
    try:
        import glob as glob_mod
        paths = []
        for f in files.split(","):
            f = f.strip()
            matches = glob_mod.glob(f)
            if matches:
                paths.extend(matches)
            elif os.path.exists(f):
                paths.append(f)
        if not paths:
            return json.dumps({"error": "Nenhum arquivo encontrado"}, ensure_ascii=False)
        params = json.loads(params_json) if params_json else {}
        from tools.gpu_batch_processor import batch_process_images, gpu_batch_processor
        def _op(img_path):
            from PIL import Image
            img = Image.open(img_path)
            if operation == "resize":
                w = params.get("width", img.width // 2)
                h = params.get("height", img.height // 2)
                img = img.resize((w, h), Image.LANCZOS)
            elif operation == "convert":
                fmt = params.get("format", "PNG")
                output = img_path.rsplit(".", 1)[0] + f".{fmt.lower()}"
                img.save(output, fmt)
                return output
            output = img_path.rsplit(".", 1)[0] + f"_{operation}.png"
            img.save(output)
            return output
        results = batch_process_images(paths, _op, batch_size=params.get("batch_size", 4))
        output = [{"file": paths[i], "success": r.success, "duration": round(r.duration, 2),
                    "gpu": r.gpu_used} for i, r in enumerate(results)]
        stats = gpu_batch_processor.get_stats()
        return json.dumps({"results": output, "total": len(output),
                            "success": sum(1 for r in results if r.success),
                            "failed": sum(1 for r in results if not r.success),
                            "stats": stats}, ensure_ascii=False)
    except Exception as e:
        logger.error("GPU batch tool error: %s", e)
        return json.dumps({"error": str(e)}, ensure_ascii=False)


# ─── CANVA / DESIGN SYSTEM TOOL ──────────────────────

TOOL_CANVAS_DESIGN = {
    "name": "canvas_design",
    "description": "Cria designs profissionais estilo Canva com templates, layers, textos, formas, blend modes. Gera layouts completos.",
    "parameters": {
        "type": "object",
        "properties": {
            "template": {"type": "string",
                          "enum": ["social_post", "social_story", "banner", "presentation", "flyer",
                                   "logo", "thumbnail", "certificate", "business_card", "cover_photo", "poster"],
                          "description": "Template de design"},
            "title": {"type": "string", "description": "Titulo principal do design"},
            "subtitle": {"type": "string", "description": "Subtitulo ou texto secundario"},
            "palette": {"type": "string", "description": "Paleta de cores em hex separadas por virgula (ex: '#ff0000,#00ff00,#0000ff')"},
            "output_format": {"type": "string", "enum": ["png", "jpg", "webp"], "description": "Formato de saida"},
        },
        "required": ["template", "title"],
    },
}


def canvas_design_action(template: str, title: str, subtitle: str = "", palette: str = "", output_format: str = "png") -> str:
    try:
        from tools.canvas_engine import CanvasEngine
        engine = CanvasEngine()
        w, h = engine._get_template_dimensions(template)
        colors = [c.strip() for c in palette.split(",")] if palette else ["#1a1a2e", "#16213e", "#e94560"]
        img = engine.create_design(template, title, subtitle, colors)
        output_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), "output", "designs")
        os.makedirs(output_dir, exist_ok=True)
        fname = f"design_{template}_{int(time.time())}.{output_format}"
        out_path = os.path.join(output_dir, fname)
        img.save(out_path)
        return json.dumps({"success": True, "output_path": out_path,
                            "template": template, "dimensions": f"{w}x{h}",
                            "format": output_format}, ensure_ascii=False)
    except Exception as e:
        logger.error("Canvas design tool error: %s", e)
        return json.dumps({"error": str(e)}, ensure_ascii=False)


# ═══════════════════════════════════════════════════════════════════
# GIT TOOLS
# ═══════════════════════════════════════════════════════════════════

TOOL_GIT_CLONE = {
    "name": "git_clone",
    "description": "Clona um repositorio Git (GitHub, GitLab, etc). Retorna o caminho local.",
    "parameters": {
        "type": "object",
        "properties": {
            "url": {"type": "string", "description": "URL do repositorio Git"},
            "destino": {"type": "string", "description": "Pasta de destino (opcional)"},
        },
        "required": ["url"],
    },
}

TOOL_GIT_STATUS = {
    "name": "git_status",
    "description": "Mostra status do repositorio Git (modificados, staged, untracked).",
    "parameters": {
        "type": "object",
        "properties": {
            "repo_path": {"type": "string", "description": "Caminho do repositorio"},
        },
    },
}

TOOL_GIT_COMMIT = {
    "name": "git_commit",
    "description": "Faz add + commit de arquivos no Git.",
    "parameters": {
        "type": "object",
        "properties": {
            "message": {"type": "string", "description": "Mensagem do commit"},
            "files": {"type": "string", "description": "Arquivos (default: todos)"},
            "repo_path": {"type": "string", "description": "Caminho do repositorio"},
        },
        "required": ["message"],
    },
}

TOOL_GIT_DIFF = {
    "name": "git_diff",
    "description": "Mostra diferencas Git (staged, unstaged, entre commits).",
    "parameters": {
        "type": "object",
        "properties": {
            "repo_path": {"type": "string", "description": "Caminho do repositorio"},
            "target": {"type": "string", "description": "Comparar com branch/commit"},
        },
    },
}

TOOL_GIT_LOG = {
    "name": "git_log",
    "description": "Mostra historico de commits.",
    "parameters": {
        "type": "object",
        "properties": {
            "repo_path": {"type": "string", "description": "Caminho do repositorio"},
            "limit": {"type": "integer", "description": "Numero de commits (default: 10)"},
        },
    },
}

TOOL_GIT_BRANCH = {
    "name": "git_branch",
    "description": "Lista, cria, muda ou deleta branches.",
    "parameters": {
        "type": "object",
        "properties": {
            "action": {"type": "string", "enum": ["list", "create", "checkout", "delete"], "description": "Acao"},
            "name": {"type": "string", "description": "Nome da branch"},
            "repo_path": {"type": "string", "description": "Caminho do repositorio"},
        },
        "required": ["action"],
    },
}

TOOL_GITHUB_SEARCH = {
    "name": "github_search",
    "description": "Busca repositorios no GitHub por palavra-chave.",
    "parameters": {
        "type": "object",
        "properties": {
            "query": {"type": "string", "description": "Termo de busca"},
            "language": {"type": "string", "description": "Filtrar por linguagem"},
            "sort": {"type": "string", "enum": ["stars", "forks", "updated"], "description": "Ordenar por"},
            "limit": {"type": "integer", "description": "Numero de resultados (default: 5)"},
        },
        "required": ["query"],
    },
}

# ═══════════════════════════════════════════════════════════════════
# DOCUMENT TOOLS
# ═══════════════════════════════════════════════════════════════════

TOOL_GERAR_PDF = {
    "name": "gerar_pdf",
    "description": "Gera PDF a partir de texto/markdown/HTML. Suporta headers, listas, tabelas.",
    "parameters": {
        "type": "object",
        "properties": {
            "conteudo": {"type": "string", "description": "Conteudo em texto ou markdown"},
            "titulo": {"type": "string", "description": "Titulo do documento"},
            "formato": {"type": "string", "enum": ["markdown", "html", "texto"], "description": "Formato do conteudo"},
            "output_path": {"type": "string", "description": "Caminho de saida (opcional)"},
        },
        "required": ["conteudo"],
    },
}

TOOL_GERAR_DOCX = {
    "name": "gerar_docx",
    "description": "Gera documento Word (.docx) a partir de texto/markdown.",
    "parameters": {
        "type": "object",
        "properties": {
            "conteudo": {"type": "string", "description": "Conteudo em texto ou markdown"},
            "titulo": {"type": "string", "description": "Titulo do documento"},
            "output_path": {"type": "string", "description": "Caminho de saida (opcional)"},
        },
        "required": ["conteudo"],
    },
}

TOOL_LER_PDF = {
    "name": "ler_pdf",
    "description": "Le e extrai texto de um arquivo PDF.",
    "parameters": {
        "type": "object",
        "properties": {
            "pdf_path": {"type": "string", "description": "Caminho do PDF"},
            "max_pages": {"type": "integer", "description": "Maximo de paginas (default: todas)"},
        },
        "required": ["pdf_path"],
    },
}

# ═══════════════════════════════════════════════════════════════════
# MEMORY TOOLS
# ═══════════════════════════════════════════════════════════════════

TOOL_MEMORIA_SALVAR = {
    "name": "memoria_salvar",
    "description": "Salva informacao na memoria do agente para consulta futura.",
    "parameters": {
        "type": "object",
        "properties": {
            "chave": {"type": "string", "description": "Chave unica"},
            "valor": {"type": "string", "description": "Conteudo a salvar"},
            "categoria": {"type": "string", "description": "Categoria (preferencia, fato, tarefa, codigo)"},
            "ttl_dias": {"type": "integer", "description": "Dias ate expirar (default: 30)"},
        },
        "required": ["chave", "valor"],
    },
}

TOOL_MEMORIA_BUSCAR = {
    "name": "memoria_buscar",
    "description": "Busca informacao salva na memoria do agente.",
    "parameters": {
        "type": "object",
        "properties": {
            "query": {"type": "string", "description": "Termo de busca"},
            "categoria": {"type": "string", "description": "Filtrar por categoria"},
        },
        "required": ["query"],
    },
}

TOOL_MEMORIA_LISTAR = {
    "name": "memoria_listar",
    "description": "Lista todas as informacoes salvas na memoria.",
    "parameters": {
        "type": "object",
        "properties": {
            "categoria": {"type": "string", "description": "Filtrar por categoria"},
            "limit": {"type": "integer", "description": "Maximo de resultados (default: 20)"},
        },
    },
}

# ═══════════════════════════════════════════════════════════════════
# DATABASE TOOLS
# ═══════════════════════════════════════════════════════════════════

TOOL_DB_QUERY = {
    "name": "db_query",
    "description": "Executa query SQL em banco SQLite.",
    "parameters": {
        "type": "object",
        "properties": {
            "query": {"type": "string", "description": "Query SQL"},
            "db_path": {"type": "string", "description": "Caminho do banco (default: mythos.db)"},
        },
        "required": ["query"],
    },
}

TOOL_DB_TABLES = {
    "name": "db_tables",
    "description": "Lista tabelas e schema de um banco SQLite.",
    "parameters": {
        "type": "object",
        "properties": {
            "db_path": {"type": "string", "description": "Caminho do banco"},
        },
    },
}

TOOL_EXEC = {
    "name": "execute_shell",
    "description": "Executa comando shell/terminal no sistema operacional.",
    "parameters": {
        "type": "object",
        "properties": {
            "command": {"type": "string", "description": "Comando shell para executar"},
        },
        "required": ["command"],
    },
}

TOOL_WEBSEARCH = {
    "name": "web_search",
    "description": "Busca na web usando DuckDuckGo.",
    "parameters": {
        "type": "object",
        "properties": {
            "query": {"type": "string", "description": "Termo de busca"},
        },
        "required": ["query"],
    },
}


# ═══════════════════════════════════════════════════════════════════
# LINT / TEST / DEPENDENCY TOOLS
# ═══════════════════════════════════════════════════════════════════

TOOL_LINT = {
    "name": "executar_lint",
    "description": "Executa linter no codigo (flake8, ruff, eslint). Detecta automaticamente o linter disponivel.",
    "parameters": {
        "type": "object",
        "properties": {
            "path": {"type": "string", "description": "Arquivo ou pasta para analisar"},
            "linter": {"type": "string", "enum": ["auto", "flake8", "ruff", "eslint", "pylint"],
                       "description": "Linter a usar (auto detecta)"},
        },
        "required": ["path"],
    },
}

TOOL_TEST = {
    "name": "executar_testes",
    "description": "Executa testes automaticos (pytest, unittest, npm test). Detecta o framework automaticamente.",
    "parameters": {
        "type": "object",
        "properties": {
            "path": {"type": "string", "description": "Arquivo de teste ou diretorio"},
            "framework": {"type": "string", "enum": ["auto", "pytest", "unittest", "npm"],
                         "description": "Framework de teste (auto detecta)"},
            "verbose": {"type": "boolean", "description": "Saida detalhada"},
        },
        "required": ["path"],
    },
}

TOOL_DEP = {
    "name": "instalar_dependencia",
    "description": "Instala dependencias de projeto (pip, npm). Detecta automaticamente o gerenciador.",
    "parameters": {
        "type": "object",
        "properties": {
            "packages": {"type": "string", "description": "Pacotes para instalar (separados por espaco)"},
            "gerenciador": {"type": "string", "enum": ["auto", "pip", "npm"],
                           "description": "Gerenciador de pacotes"},
            "arquivo": {"type": "string", "description": "Arquivo de requisitos (requirements.txt, package.json)"},
        },
    },
}

# ═══════════════════════════════════════════════════════════════════
# GIT FUNCTIONS
# ═══════════════════════════════════════════════════════════════════

def git_clone_action(url: str, destino: str = "") -> str:
    try:
        import subprocess
        if not destino:
            repo_name = url.rstrip("/").split("/")[-1].replace(".git", "")
            destino = os.path.join(os.getcwd(), repo_name)
        result = subprocess.run(["git", "clone", url, destino], capture_output=True, text=True, timeout=120)
        if result.returncode == 0:
            return json.dumps({"success": True, "path": destino}, ensure_ascii=False)
        return json.dumps({"error": result.stderr.strip()}, ensure_ascii=False)
    except subprocess.TimeoutExpired:
        return json.dumps({"error": "Clone timeout (120s)"}, ensure_ascii=False)
    except Exception as e:
        return json.dumps({"error": str(e)}, ensure_ascii=False)


def git_status_action(repo_path: str = "") -> str:
    try:
        import subprocess
        result = subprocess.run(["git", "status", "--short"], capture_output=True, text=True, cwd=repo_path or None, timeout=30)
        if result.returncode == 0:
            files = [l.strip() for l in result.stdout.strip().split("\n") if l.strip()]
            return json.dumps({"success": True, "modified_files": len(files), "files": files[:50]}, ensure_ascii=False)
        return json.dumps({"error": result.stderr.strip()}, ensure_ascii=False)
    except Exception as e:
        return json.dumps({"error": str(e)}, ensure_ascii=False)


def git_commit_action(message: str, files: str = ".", repo_path: str = "") -> str:
    try:
        import subprocess
        cwd = repo_path or None
        subprocess.run(["git", "add", files], capture_output=True, text=True, cwd=cwd, timeout=30)
        result = subprocess.run(["git", "commit", "-m", message], capture_output=True, text=True, cwd=cwd, timeout=30)
        if result.returncode == 0:
            return json.dumps({"success": True, "message": message, "output": result.stdout.strip()}, ensure_ascii=False)
        return json.dumps({"error": result.stderr.strip()}, ensure_ascii=False)
    except Exception as e:
        return json.dumps({"error": str(e)}, ensure_ascii=False)


def git_diff_action(repo_path: str = "", target: str = "") -> str:
    try:
        import subprocess
        cmd = ["git", "diff"]
        if target:
            cmd.append(target)
        result = subprocess.run(cmd, capture_output=True, text=True, cwd=repo_path or None, timeout=30)
        diff = result.stdout.strip()
        if len(diff) > 3000:
            diff = diff[:3000] + "\n... (truncado)"
        return json.dumps({"success": True, "diff": diff}, ensure_ascii=False)
    except Exception as e:
        return json.dumps({"error": str(e)}, ensure_ascii=False)


def git_log_action(repo_path: str = "", limit: int = 10) -> str:
    try:
        import subprocess
        result = subprocess.run(["git", "log", "--oneline", f"-{limit}"], capture_output=True, text=True, cwd=repo_path or None, timeout=30)
        commits = [l.strip() for l in result.stdout.strip().split("\n") if l.strip()]
        return json.dumps({"success": True, "count": len(commits), "commits": commits}, ensure_ascii=False)
    except Exception as e:
        return json.dumps({"error": str(e)}, ensure_ascii=False)


def git_branch_action(action: str, name: str = "", repo_path: str = "") -> str:
    try:
        import subprocess
        cwd = repo_path or None
        if action == "list":
            result = subprocess.run(["git", "branch", "-a"], capture_output=True, text=True, cwd=cwd, timeout=30)
            branches = [l.strip().replace("* ", "") for l in result.stdout.strip().split("\n") if l.strip()]
            return json.dumps({"success": True, "branches": branches}, ensure_ascii=False)
        elif action == "create" and name:
            result = subprocess.run(["git", "checkout", "-b", name], capture_output=True, text=True, cwd=cwd, timeout=30)
        elif action == "checkout" and name:
            result = subprocess.run(["git", "checkout", name], capture_output=True, text=True, cwd=cwd, timeout=30)
        elif action == "delete" and name:
            result = subprocess.run(["git", "branch", "-D", name], capture_output=True, text=True, cwd=cwd, timeout=30)
        else:
            return json.dumps({"error": f"Acao '{action}' invalida"}, ensure_ascii=False)
        if result.returncode == 0:
            return json.dumps({"success": True, "action": action, "branch": name}, ensure_ascii=False)
        return json.dumps({"error": result.stderr.strip()}, ensure_ascii=False)
    except Exception as e:
        return json.dumps({"error": str(e)}, ensure_ascii=False)


def github_search_action(query: str, language: str = "", sort: str = "stars", limit: int = 5) -> str:
    try:
        url = f"https://api.github.com/search/repositories?q={query}"
        if language:
            url += f"+language:{language}"
        url += f"&sort={sort}&per_page={limit}"
        req = urllib.request.Request(url, headers={"Accept": "application/vnd.github.v3+json"})
        with urllib.request.urlopen(req, timeout=15) as resp:
            data = json.loads(resp.read().decode())
        repos = [{"name": i["full_name"], "stars": i["stargazers_count"], "description": (i.get("description") or "")[:100], "url": i["html_url"], "language": i.get("language", "")} for i in data.get("items", [])[:limit]]
        return json.dumps({"success": True, "count": len(repos), "repos": repos}, ensure_ascii=False)
    except Exception as e:
        return json.dumps({"error": str(e)}, ensure_ascii=False)


# ═══════════════════════════════════════════════════════════════════
# DOCUMENT FUNCTIONS
# ═══════════════════════════════════════════════════════════════════

def gerar_pdf_action(conteudo: str, titulo: str = "", formato: str = "markdown", output_path: str = "") -> str:
    try:
        from reportlab.lib.pagesizes import A4
        from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer
        from reportlab.lib.styles import getSampleStyleSheet
        if not output_path:
            output_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), "output", "documents")
            os.makedirs(output_dir, exist_ok=True)
            output_path = os.path.join(output_dir, f"documento_{int(time.time())}.pdf")
        doc = SimpleDocTemplate(output_path, pagesize=A4)
        styles = getSampleStyleSheet()
        story = []
        if titulo:
            story.append(Paragraph(titulo, styles["Title"]))
            story.append(Spacer(1, 12))
        for line in conteudo.split("\n"):
            if line.startswith("## "):
                story.append(Paragraph(line[3:], styles["Heading2"]))
            elif line.startswith("# "):
                story.append(Paragraph(line[2:], styles["Heading1"]))
            elif line.startswith("- "):
                story.append(Paragraph(f"&bull; {line[2:]}", styles["Normal"]))
            elif line.strip():
                story.append(Paragraph(line, styles["Normal"]))
            story.append(Spacer(1, 6))
        doc.build(story)
        return json.dumps({"success": True, "output_path": output_path, "format": "pdf"}, ensure_ascii=False)
    except ImportError:
        return json.dumps({"error": "pip install reportlab"}, ensure_ascii=False)
    except Exception as e:
        return json.dumps({"error": str(e)}, ensure_ascii=False)


def gerar_docx_action(conteudo: str, titulo: str = "", output_path: str = "") -> str:
    try:
        from docx import Document as DocxDoc
        if not output_path:
            output_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), "output", "documents")
            os.makedirs(output_dir, exist_ok=True)
            output_path = os.path.join(output_dir, f"documento_{int(time.time())}.docx")
        doc = DocxDoc()
        if titulo:
            doc.add_heading(titulo, level=0)
        for line in conteudo.split("\n"):
            if line.startswith("## "):
                doc.add_heading(line[3:], level=2)
            elif line.startswith("# "):
                doc.add_heading(line[2:], level=1)
            elif line.startswith("- "):
                doc.add_paragraph(line[2:], style="List Bullet")
            elif line.strip():
                doc.add_paragraph(line)
        doc.save(output_path)
        return json.dumps({"success": True, "output_path": output_path, "format": "docx"}, ensure_ascii=False)
    except ImportError:
        return json.dumps({"error": "pip install python-docx"}, ensure_ascii=False)
    except Exception as e:
        return json.dumps({"error": str(e)}, ensure_ascii=False)


def ler_pdf_action(pdf_path: str, max_pages: int = 0) -> str:
    try:
        import PyPDF2
        reader = PyPDF2.PdfReader(pdf_path)
        total = len(reader.pages)
        pages_to_read = min(total, max_pages) if max_pages > 0 else total
        text = ""
        for i in range(pages_to_read):
            text += reader.pages[i].extract_text() or ""
        if len(text) > 5000:
            text = text[:5000] + "\n... (truncado)"
        return json.dumps({"success": True, "pages": total, "text": text}, ensure_ascii=False)
    except ImportError:
        return json.dumps({"error": "pip install PyPDF2"}, ensure_ascii=False)
    except Exception as e:
        return json.dumps({"error": str(e)}, ensure_ascii=False)


# ═══════════════════════════════════════════════════════════════════
# MEMORY FUNCTIONS
# ═══════════════════════════════════════════════════════════════════

def _get_mem_file():
    mem_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), "core", "data", "agent_memory")
    os.makedirs(mem_dir, exist_ok=True)
    return os.path.join(mem_dir, "memory.json")


def memoria_salvar_action(chave: str, valor: str, categoria: str = "geral", ttl_dias: int = 30) -> str:
    try:
        mem_file = _get_mem_file()
        memory = {}
        if os.path.exists(mem_file):
            with open(mem_file, "r", encoding="utf-8") as f:
                memory = json.load(f)
        memory[chave] = {"valor": valor, "categoria": categoria, "criado": time.time(), "expira": time.time() + (ttl_dias * 86400), "acessos": 0}
        with open(mem_file, "w", encoding="utf-8") as f:
            json.dump(memory, f, ensure_ascii=False, indent=2)
        return json.dumps({"success": True, "chave": chave}, ensure_ascii=False)
    except Exception as e:
        return json.dumps({"error": str(e)}, ensure_ascii=False)


def memoria_buscar_action(query: str, categoria: str = "") -> str:
    try:
        mem_file = _get_mem_file()
        if not os.path.exists(mem_file):
            return json.dumps({"success": True, "results": []}, ensure_ascii=False)
        with open(mem_file, "r", encoding="utf-8") as f:
            memory = json.load(f)
        now = time.time()
        results = []
        for k, v in memory.items():
            if v.get("expira", 0) < now:
                continue
            if categoria and v.get("categoria") != categoria:
                continue
            if query.lower() in k.lower() or query.lower() in v.get("valor", "").lower():
                v["acessos"] = v.get("acessos", 0) + 1
                results.append({"chave": k, "valor": v["valor"][:500], "categoria": v.get("categoria", "")})
        with open(mem_file, "w", encoding="utf-8") as f:
            json.dump(memory, f, ensure_ascii=False, indent=2)
        return json.dumps({"success": True, "count": len(results), "results": results[:10]}, ensure_ascii=False)
    except Exception as e:
        return json.dumps({"error": str(e)}, ensure_ascii=False)


def memoria_listar_action(categoria: str = "", limit: int = 20) -> str:
    try:
        mem_file = _get_mem_file()
        if not os.path.exists(mem_file):
            return json.dumps({"success": True, "items": []}, ensure_ascii=False)
        with open(mem_file, "r", encoding="utf-8") as f:
            memory = json.load(f)
        now = time.time()
        items = [{"chave": k, "valor": v["valor"][:200], "categoria": v.get("categoria", "")} for k, v in memory.items() if v.get("expira", 0) >= now and (not categoria or v.get("categoria") == categoria)]
        return json.dumps({"success": True, "count": len(items), "items": items[:limit]}, ensure_ascii=False)
    except Exception as e:
        return json.dumps({"error": str(e)}, ensure_ascii=False)


# ═══════════════════════════════════════════════════════════════════
# DATABASE FUNCTIONS
# ═══════════════════════════════════════════════════════════════════

def db_query_action(query: str, db_path: str = "mythos.db") -> str:
    try:
        import sqlite3
        if not os.path.isabs(db_path):
            db_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data", db_path)
        conn = sqlite3.connect(db_path)
        cursor = conn.cursor()
        cursor.execute(query)
        if query.strip().upper().startswith(("SELECT", "PRAGMA")):
            rows = cursor.fetchall()
            cols = [d[0] for d in cursor.description] if cursor.description else []
            conn.close()
            return json.dumps({"success": True, "rows": len(rows), "columns": cols, "data": [dict(zip(cols, r)) for r in rows[:100]]}, ensure_ascii=False, default=str)
        else:
            conn.commit()
            affected = cursor.rowcount
            conn.close()
            return json.dumps({"success": True, "affected_rows": affected}, ensure_ascii=False)
    except Exception as e:
        return json.dumps({"error": str(e)}, ensure_ascii=False)


def db_tables_action(db_path: str = "mythos.db") -> str:
    try:
        import sqlite3
        if not os.path.isabs(db_path):
            db_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data", db_path)
        conn = sqlite3.connect(db_path)
        cursor = conn.cursor()
        cursor.execute("SELECT name FROM sqlite_master WHERE type='table' ORDER BY name")
        tables = [row[0] for row in cursor.fetchall()]
        schemas = {}
        for t in tables:
            cursor.execute(f"PRAGMA table_info({t})")
            schemas[t] = [{"name": r[1], "type": r[2], "pk": bool(r[5])} for r in cursor.fetchall()]
        conn.close()
        return json.dumps({"success": True, "count": len(tables), "tables": tables, "schemas": schemas}, ensure_ascii=False)
    except Exception as e:
        return json.dumps({"error": str(e)}, ensure_ascii=False)


TOOLS = {
    "run_python": {"fn": run_python_action, "schema": TOOL_1},
    "gerar_imagem": {"fn": generate_image, "schema": TOOL_2},
    "pesquisar_web": {"fn": enhanced_search, "schema": TOOL_3},
    "voice_speak": {"fn": voice_speak, "schema": TOOL_4},
    "ler_arquivo": {"fn": read_file, "schema": TOOL_5},
    "escrever_arquivo": {"fn": write_file, "schema": TOOL_6},
    "listar_diretorio": {"fn": list_directory, "schema": TOOL_7},
    "executar_comando": {"fn": run_command, "schema": TOOL_8},
    "obter_data_hora": {"fn": lambda: datetime.datetime.now().strftime("%d/%m/%Y %H:%M:%S"), "schema": TOOL_9},
    "obter_clima": {"fn": get_weather, "schema": TOOL_10},
    "obter_noticias": {"fn": get_news, "schema": TOOL_11},
    "calcular": {"fn": calculate, "schema": TOOL_12},
    "obter_localizacao_ip": {"fn": get_ip_location, "schema": TOOL_13},
    "tradutor": {"fn": translate, "schema": TOOL_14},
    "resumir_texto": {"fn": summarize_text, "schema": TOOL_15},
    "gerar_qrcode": {"fn": generate_qrcode, "schema": TOOL_16},
    "encurtar_url": {"fn": shorten_url, "schema": TOOL_17},
    "obter_cotacao": {"fn": get_exchange_rate, "schema": TOOL_18},
    "obter_papel_parede": {"fn": get_wallpaper, "schema": TOOL_19},
    "obter_cep": {"fn": get_cep, "schema": TOOL_20},
    "obter_dados_publicos": {"fn": get_public_data, "schema": TOOL_21},
    "converter_moeda": {"fn": convert_currency, "schema": TOOL_22},
    "obter_piada": {"fn": get_joke, "schema": TOOL_23},
    "obter_conselho": {"fn": get_advice, "schema": TOOL_24},
    "obter_letra_musica": {"fn": get_lyrics, "schema": TOOL_25},
    "obter_citacao": {"fn": get_quote, "schema": TOOL_26},
    "obter_definicao": {"fn": get_definition, "schema": TOOL_27},
    "obter_anime": {"fn": get_anime, "schema": TOOL_28},
    "obter_filme": {"fn": get_movie, "schema": TOOL_29},
    "obter_github": {"fn": get_github, "schema": TOOL_30},
    "obter_wikipedia": {"fn": get_wikipedia, "schema": TOOL_31},
    "obter_letra_musica_alt": {"fn": get_lyrics_alt, "schema": TOOL_32},
    "criar_pasta": {"fn": criar_pasta, "schema": TOOL_MKDIR},
    "apagar": {"fn": apagar, "schema": TOOL_DELETE},
    "copiar": {"fn": copiar, "schema": TOOL_COPY},
    "mover": {"fn": mover, "schema": TOOL_MOVE},
    "adicionar_arquivo": {"fn": adicionar_arquivo, "schema": TOOL_APPEND},
    "info_arquivo": {"fn": info_arquivo, "schema": TOOL_FILE_INFO},
    "explorar_pasta": {"fn": explorar_pasta, "schema": TOOL_WALK},
    "buscar_arquivos": {"fn": buscar_arquivos, "schema": TOOL_SEARCH},
    "ler_arquivo_linhas": {"fn": ler_arquivo_linhas, "schema": TOOL_READ_RANGE},
    "escrever_linhas": {"fn": escrever_linhas, "schema": TOOL_WRITE_LINES},
    "criar_arquivo": {"fn": criar_arquivo, "schema": TOOL_TOUCH},
    "renomear": {"fn": renomear, "schema": TOOL_RENAME},
    "existe": {"fn": existe, "schema": TOOL_EXISTS},
    "arvore": {"fn": arvore, "schema": TOOL_TREE},
    "delegar_tarefa": {"fn": delegar_tarefa, "schema": TOOL_DELEGATE},
    "delegar_multiplas": {"fn": delegar_multiplas, "schema": TOOL_MULTI_DELEGATE},
    "auto_plano": {"fn": auto_plano, "schema": TOOL_AUTO_PLAN},
    "editar_foto": {"fn": photo_edit_action, "schema": TOOL_PHOTO_EDIT},
    "ai_photo": {"fn": ai_photo_action, "schema": TOOL_AI_PHOTO},
    "criar_video": {"fn": video_edit_action, "schema": TOOL_VIDEO_EDITOR},
    "asian_ai": {"fn": asian_ai_action, "schema": TOOL_ASIAN_AI},
    "western_ai": {"fn": western_ai_action, "schema": TOOL_WESTERN_AI},
    "global_ai": {"fn": global_ai_action, "schema": TOOL_GLOBAL_AI},
    "baixar_arquivo": {"fn": baixar_arquivo, "schema": TOOL_DOWNLOAD},
    "clone_site": {"fn": clone_site, "schema": TOOL_CLONE_SITE},
    "zipar": {"fn": zipar, "schema": TOOL_ZIP},
    "descompactar": {"fn": descompactar, "schema": TOOL_UNZIP},
    "substituir_no_arquivo": {"fn": substituir_no_arquivo, "schema": TOOL_REPLACE},
    "visual_rag": {"fn": visual_rag_action, "schema": TOOL_VISUAL_RAG},
    "project_pipeline": {"fn": project_pipeline_action, "schema": TOOL_PROJECT_PIPELINE},
    "gpu_batch_process": {"fn": gpu_batch_action, "schema": TOOL_GPU_BATCH},
    "canvas_design": {"fn": canvas_design_action, "schema": TOOL_CANVAS_DESIGN},
    "volktra": {"fn": volktra_action, "schema": TOOL_VOLKTRA},
    "video_factory": {"fn": video_factory_action, "schema": TOOL_VIDEO_FACTORY},

    # ═══ ALIASES (nomes fantasma do system prompt) ═══
    "execute_python": {"fn": run_python_action, "schema": TOOL_1},
    "execute_shell": {"fn": run_command, "schema": TOOL_EXEC},
    "web_search": {"fn": enhanced_search, "schema": TOOL_WEBSEARCH},
    "github_search": {"fn": github_search_action, "schema": TOOL_GITHUB_SEARCH},
    "git_clone": {"fn": git_clone_action, "schema": TOOL_GIT_CLONE},

    # ═══ GIT TOOLS ═══
    "git_status": {"fn": git_status_action, "schema": TOOL_GIT_STATUS},
    "git_commit": {"fn": git_commit_action, "schema": TOOL_GIT_COMMIT},
    "git_diff": {"fn": git_diff_action, "schema": TOOL_GIT_DIFF},
    "git_log": {"fn": git_log_action, "schema": TOOL_GIT_LOG},
    "git_branch": {"fn": git_branch_action, "schema": TOOL_GIT_BRANCH},

    # ═══ DOCUMENT TOOLS ═══
    "gerar_pdf": {"fn": gerar_pdf_action, "schema": TOOL_GERAR_PDF},
    "gerar_docx": {"fn": gerar_docx_action, "schema": TOOL_GERAR_DOCX},
    "ler_pdf": {"fn": ler_pdf_action, "schema": TOOL_LER_PDF},

    # ═══ MEMORY TOOLS ═══
    "memoria_salvar": {"fn": memoria_salvar_action, "schema": TOOL_MEMORIA_SALVAR},
    "memoria_buscar": {"fn": memoria_buscar_action, "schema": TOOL_MEMORIA_BUSCAR},
    "memoria_listar": {"fn": memoria_listar_action, "schema": TOOL_MEMORIA_LISTAR},

    # ═══ DATABASE TOOLS ═══
    "db_query": {"fn": db_query_action, "schema": TOOL_DB_QUERY},
    "db_tables": {"fn": db_tables_action, "schema": TOOL_DB_TABLES},
}


def call_tool(name: str, params: dict = None) -> str:
    """Chama uma ferramenta registrada pelo nome."""
    if params is None:
        params = {}
    tool = TOOLS.get(name)
    if not tool:
        return f"Ferramenta '{name}' nao encontrada."
    try:
        result = tool["fn"](**params)
        if isinstance(result, dict):
            result = json.dumps(result, ensure_ascii=False, default=str)
        return str(result)
    except Exception as e:
        logger.error(f"Tool '{name}' error: {e}")
        return f"Erro ao executar {name}: {e}"


def get_tools_schema() -> list:
    """Retorna lista de schemas JSON para todas as ferramentas registradas."""
    return [t["schema"] for t in TOOLS.values()]
