# IA Local — Qwen2.5 3B

Chat de IA que corre **100 % en la máquina**, sin API ni internet después de
la primera descarga. Incluye un modo RAG para preguntar sobre PDFs.

## Modelo

| Dato | Valor |
|---|---|
| Modelo | Qwen2.5-3B-Instruct |
| Formato | GGUF |
| Cuantización | Q4_K_M |
| Archivo | `qwen2.5-3b-instruct-q4_k_m.gguf` |
| Tamaño | 2.104.932.768 bytes (~2,0 GB) |
| SHA-256 | `626b4a6678b86442240e33df819e00132d3ba7dddfe1cdc4fbb18e0a9615c62d` |
| Origen | [Qwen/Qwen2.5-3B-Instruct-GGUF](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct-GGUF) |
| Licencia | Apache 2.0 |

El modelo **no se sube al repositorio**. Se descarga una vez y queda en
`models/`.

## Descargar el modelo

### Opción 1 — `huggingface-cli` (recomendada)

```bash
pip install -U huggingface_hub

huggingface-cli download Qwen/Qwen2.5-3B-Instruct-GGUF \
  qwen2.5-3b-instruct-q4_k_m.gguf \
  --local-dir models
```

En versiones nuevas el comando se llama `hf`:

```bash
hf download Qwen/Qwen2.5-3B-Instruct-GGUF \
  qwen2.5-3b-instruct-q4_k_m.gguf \
  --local-dir models
```

### Opción 2 — `curl`

```bash
mkdir -p models
curl -L -o models/qwen2.5-3b-instruct-q4_k_m.gguf \
  https://huggingface.co/Qwen/Qwen2.5-3B-Instruct-GGUF/resolve/main/qwen2.5-3b-instruct-q4_k_m.gguf
```

### Opción 3 — desde Python

```python
from huggingface_hub import hf_hub_download

hf_hub_download(
    repo_id="Qwen/Qwen2.5-3B-Instruct-GGUF",
    filename="qwen2.5-3b-instruct-q4_k_m.gguf",
    local_dir="./models",
)
```

### Verificar la descarga

```bash
sha256sum models/qwen2.5-3b-instruct-q4_k_m.gguf
```

Tiene que coincidir con el hash de la tabla. Si no coincide, borrar el archivo
y descargarlo de nuevo.

## Modelo de embeddings (solo RAG)

`rag.py` usa `sentence-transformers/all-MiniLM-L6-v2` (~90 MB). Se descarga
solo la primera vez y queda en `~/.cache/huggingface`. Tampoco se sube.

## Instalación

Requiere **Python 3.12** y ~3 GB de RAM libre para cargar el modelo.

```bash
python3 -m venv entorno
source entorno/bin/activate
pip install -r requirements.txt
```

> `llama-cpp-python` compila en la instalación. Si falla, instalar
> `build-essential` y `cmake`.

## Uso

```bash
python index.py     # chat
python rag.py       # chat con los PDFs de docs/
```

En `rag.py` los documentos se leen de `docs/*.pdf`. No se versionan: cada uno
pone los suyos en esa carpeta.

## Estructura

| Archivo | Qué hace |
|---|---|
| `index.py` | Chat por consola con historial en `historial.txt` |
| `rag.py` | Carga PDFs, los vectoriza en ChromaDB y responde con contexto |
| `requirements.txt` | Dependencias fijadas |
| `docs/` | PDFs de trabajo (locales, no versionados) |
| `docs/experimentos/` | Fragmento del cálculo de K-óptimo del parcial (no ejecutable solo) |
| `models/` | GGUF descargado (local, no versionado) |
| `entorno/` | Entorno virtual de Python (local) |

## Qué no se versiona

- `models/` y `*.gguf` — el modelo pesa 2 GB y se descarga con este documento.
- `entorno/` — entorno virtual.
- `docs/*.pdf` — documentos de cada usuario.
- `historial.txt` / `historial.json` — conversaciones locales.
- `.qodo/` y `__pycache__/` — herramientas y caché.
