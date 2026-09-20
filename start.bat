@echo off
chcp 65001 >nul
cls
echo.
echo   ╔══════════════════════════════════════════════════╗
echo   ║        MYTHOS AI v4.0 - Sistema Multi-Agente    ║
echo   ║        12 Agentes • 32 Ferramentas • Evolutivo   ║
echo   ╚══════════════════════════════════════════════════╝
echo.

:: Check Python
python --version >nul 2>&1
if errorlevel 1 (
    echo   [ERRO] Python nao encontrado! Instale Python 3.11+
    pause
    exit /b 1
)
python -c "import sys; exit(0 if sys.version_info >= (3,10) else 1)" >nul 2>&1
if errorlevel 1 (
    echo   [ERRO] Python 3.10+ necessario (versao atual:)
    python --version
    pause
    exit /b 1
)
echo   [OK] Python
python --version

:: Virtual env
if not exist "venv" (
    echo   [..] Criando ambiente virtual...
    python -m venv venv
    if errorlevel 1 (
        echo   [ERRO] Falha ao criar venv
        pause
        exit /b 1
    )
    echo   [OK] Ambiente virtual criado
)
call venv\Scripts\activate.bat >nul 2>&1

:: Dependencies
echo   [..] Verificando dependencias...
pip install -r requirements.txt --quiet 2>nul
if errorlevel 1 (
    echo   [AVISO] Algumas dependencias podem estar faltando
) else (
    echo   [OK] Dependencias instaladas
)

:: Build frontend
if exist "frontend\node_modules" (
    echo   [OK] Frontend React pronto
) else (
    echo   [..] Instalando frontend...
    cd frontend
    call npm install --silent 2>nul
    call npm run build --silent 2>nul
    cd ..
    if exist "frontend\dist" (
        echo   [OK] Frontend compilado
    ) else (
        echo   [AVISO] Frontend nao compilado (npm run build manual)
    )
)

:: .env check
if exist ".env" (
    findstr "GROQ_API_KEY=" .env | findstr /V "=$" >nul
    if errorlevel 1 (
        echo   [AVISO] GROQ_API_KEY vazia. Configure em .env para modo cloud
    ) else (
        echo   [OK] API Key Groq configurada
    )
)

echo.
echo   ╔══════════════════════════════════════════════════╗
echo   ║     🚀 Iniciando MYTHOS AI v4.0...              ║
echo   ║     http://localhost:8000                       ║
echo   ╚══════════════════════════════════════════════════╝
echo.
echo   [INFO] Aguarde ~20s para o servidor carregar...

:: uvloop nao existe no Windows; uvicorn usa asyncio por padrao (web/app.py detecta uvloop no Linux)
uvicorn web.app:socket_app --host 0.0.0.0 --port 8000 --http httptools --limit-concurrency 1000 --timeout-keep-alive 30 --ws-ping-interval 25 --ws-ping-timeout 10
pause
