import sys; sys.path.insert(0, '.')
from llm.model_manager import manager
import time

models = manager.list_available()
downloaded = manager.list_downloaded()
downloaded_ids = [m["id"] for m in downloaded]

print(f" Modelos disponiveis: {len(models)}")
print(f" Ja baixados: {len(downloaded)}")
print()

total_size = 0
for m in models:
    if m["id"] not in downloaded_ids:
        total_size += m["size_mb"]
        print(f"  Pendente: {m['id']:20s} ~{m['size_mb']}MB  {m['quality']}")

print(f"\n Total a baixar: ~{total_size / 1024:.1f} GB")
print()

for m in models:
    if m["id"] not in downloaded_ids:
        print(f"\n Baixando {m['id']} ({m['file']})...")
        print(f"  Tamanho: ~{m['size_mb']}MB | Qualidade: {m['quality']}")
        success, result = manager.download_model(m["id"])
        if success:
            print(f"  OK: {result}")
        else:
            print(f"  FALHOU: {result}")
        print()

print("\n Finalizado!")
print(f" Modelos baixados: {len(manager.list_downloaded())}")
