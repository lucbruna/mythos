from fastapi import Request
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates

import os

_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
templates = Jinja2Templates(directory=os.path.join(_root, "templates"))


def register_pages(app):
    @app.get("/", response_class=HTMLResponse)
    async def index(request: Request):
        return templates.TemplateResponse(request, "index.html")

    @app.get("/dashboard", response_class=HTMLResponse)
    async def dashboard(request: Request):
        return templates.TemplateResponse(request, "dashboard.html")

    @app.get("/video-editor", response_class=HTMLResponse)
    async def video_editor(request: Request):
        return templates.TemplateResponse(request, "video_editor.html")

    @app.get("/login", response_class=HTMLResponse)
    async def login_page():
        return HTMLResponse("""<!DOCTYPE html>
<html><head><meta charset="utf-8"><title>MYTHOS AI - Login</title>
<style>
*{margin:0;padding:0;box-sizing:border-box}
body{font-family:Arial,sans-serif;background:#0a0a0f;color:#fff;display:flex;justify-content:center;align-items:center;height:100vh}
.login-box{background:#1a1a2e;padding:40px;border-radius:12px;width:360px;text-align:center}
h1{font-size:24px;margin-bottom:8px;color:#7c3aed}
p{color:#888;margin-bottom:24px;font-size:14px}
input{width:100%;padding:12px;background:#16213e;border:1px solid #333;border-radius:8px;color:#fff;font-size:16px;margin-bottom:16px}
button{width:100%;padding:12px;background:#7c3aed;border:none;border-radius:8px;color:#fff;font-size:16px;cursor:pointer}
button:hover{background:#6d28d9}
.error{color:#ef4444;font-size:14px;margin-top:8px;display:none}
</style></head><body>
<div class="login-box">
<h1>\U0001f510 MYTHOS AI</h1>
<p>Entre com sua senha para acessar o dashboard</p>
<input type="password" id="password" placeholder="Senha" onkeydown="if(event.key==='Enter')login()">
<button onclick="login()">Entrar</button>
<div class="error" id="error">Senha incorreta</div>
</div>
<script>
async function login(){
const pwd=document.getElementById('password').value;
const r=await fetch('/api/auth/login',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({password:pwd})});
const d=await r.json();
if(d.success){window.location.href='/'}else{document.getElementById('error').style.display='block'}
}
</script></body></html>""")
