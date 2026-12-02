import glob
import os
import chromadb
from pypdf import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer
from sentence_transformers import util
from llama_cpp import Llama
import pandas as pd

MODEL_PATH = "./models/qwen2.5-3b-instruct-q4_k_m.gguf" 
DOCS = "./docs/*.pdf"

print("Cargando modelo de Embeddings")
embedding_model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

# 1
print("Cargando LLM Qwen2.5 en memoria RAM...")
llm = Llama(
    model_path=MODEL_PATH,
    n_ctx=2048,
    n_threads=4,
    verbose=False
)

cliente_chroma = chromadb.Client()

try:
    cliente_chroma.delete_collection(name="documentos_db")
except Exception:
    pass

coleccion = cliente_chroma.create_collection(name="documentos_db")

archivos_pdf = glob.glob(DOCS)

if not archivos_pdf:
    print(f"\n[ERROR] No se encontraron archivos PDF en la carpeta ./documentos/")
    exit()

splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=150)
chunks_totales = []
metadatos_totales = []

for ruta_pdf in archivos_pdf:
    nombre_archivo = os.path.basename(ruta_pdf)
    print(f"\nAnalizando el archivo '{nombre_archivo}'...")
    
    try:
        reader = PdfReader(ruta_pdf)
        for numero_pag, pagina in enumerate(reader.pages):
            texto_pagina = pagina.extract_text()
            if texto_pagina:
                chunks_pagina = splitter.split_text(texto_pagina)
                
                for chunk in chunks_pagina:
                    chunks_totales.append(chunk)
                    metadatos_totales.append({
                        "pagina": numero_pag + 1, 
                        "fuente": nombre_archivo
                    })
    except Exception as e:
        print(f"Error leyendo {nombre_archivo}: {e}")


print("Guardando conocimiento vectorial en ChromaDB...")
id_chunks = [str(i) for i in range(len(chunks_totales))]

coleccion.add(
    ids=id_chunks,
    documents=chunks_totales,
    metadatas=metadatos_totales, 
    embeddings=embedding_model.encode(chunks_totales).tolist() 
)
print(f"¡Base de datos lista con {len(archivos_pdf)} documento(s) procesado(s)!")


datos = coleccion.get()
df = pd.DataFrame({
    "id" : datos["ids"],
    "documento" : datos["documents"]
})
df
print("\nTABLA DATAFRAMES\n")
print(df)

def pregunta2():
    PDF_PATH = "habitos.pdf"
    cliente_chroma = chromadb.Client()

    try:
        cliente_chroma.delete_collection(name="habitos_db")
    except Exception:
        pass

    coleccion = cliente_chroma.create_collection(name="habitos_db")

    print(f"\nLeyendo el archivo {PDF_PATH}...")
    reader = PdfReader(PDF_PATH)
    texto_completo = ""
    for pagina in reader.pages:
        texto_completo += pagina.extract_text() + "\n"

    print("Picando el texto y vectorizando en ChromaDB...")
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=400,
        chunk_overlap=100
    )
    chunks = splitter.split_text(texto_completo)

    # Insertar en Chroma DB
    id_chunks = [str(i) for i in range(len(chunks))]
    coleccion.add(
        ids=id_chunks,
        documents=chunks,
        embeddings=embedding_model.encode(chunks).tolist() 
    )
    print("¡Base de datos lista para consultar!")

# def busqueda_semantica(pregunta):
#     pregunta_embebida = embedding_model.encode([pregunta])
#     resultados = util.semantic_search(
#         pregunta_embebida,
#         informacion_embebida,
#         top_k = 10
#     )

#     respuesta = []

#     for i in resultados[0]:
#         respuesta.append(informacion[i['corpus_id']])
#     return str(respuesta)


def busqueda_semantica_chroma(pregunta):
    """Busca en ChromaDB los 2 fragmentos más relevantes para la pregunta."""
    pregunta_embebida = embedding_model.encode([pregunta]).tolist()
    
    resultado = coleccion.query(
        query_embeddings=pregunta_embebida,
        n_results=8
    )
    return str(resultado['documents'][0])

def encontrar_k_optimo_bruto(pregunta):    
    pregunta_embebida = embedding_model.encode(pregunta, convert_to_tensor=True).tolist()

    corpus_embeddings = embedding_model.encode(chunks_totales, convert_to_tensor=True)
    
    resultados = util.semantic_search(pregunta_embebida, corpus_embeddings, top_k=10)[0]
    
    print(f"Pregunta analizada: '{pregunta}'\n")
    
    for k in range(1, 11):
        if k - 1 < len(resultados):
            hit = resultados[k - 1]
            score = hit['score']
            chunk_id = hit['corpus_id']
            
            texto_chunk = chunks_totales[chunk_id][:150].replace('\n', ' ') 
            
            color = VERDE if score >= 0.5 else '\033[91m'
            
            print(f"K={k:<2} | Score: {color}{score:.4f}{RESET} | Texto: {texto_chunk}...")
        else:
            print(f"K={k:<2} | No hay más chunks disponibles.")
            

def generar_respuesta_rag(pregunta):
    """Arma el prompt estricto con el contexto encontrado y llama a Qwen."""
    
    contexto_encontrado = busqueda_semantica_chroma(pregunta)
    
    prompt_sistema = f"""Eres un asistente documental.
Reglas:
1. Usa únicamente la información del contexto proporcionado.
2. No inventes datos.
3. Si la respuesta a la pregunta no está en el contexto, responde: "No encontré la información".
CONTEXTO RECUPERADO DEL DOCUMENTO:
{contexto_encontrado}"""

    mensajes_chat = [
        {"role": "system", "content": prompt_sistema},
        {"role": "user", "content": pregunta}
    ]

    print("\nLeyendo el documento y pensando...")
    
    respuesta = llm.create_chat_completion(
        messages=mensajes_chat,
        temperature=0.7,
        top_p=0.9,
        repeat_penalty=1.0,
        max_tokens=300,
    )

    return respuesta["choices"][0]["message"]["content"]

if __name__ == "__main__":
    CYAN = '\033[96m'
    VERDE = '\033[92m'
    RESET = '\033[0m'
    MAGENTA = '\033[95m'
    AMARILLO = '\033[93m'
    RESET = '\033[0m'

    logo = f"""{MAGENTA}
  ██████╗ ██╗    ██╗███████╗███╗   ██╗
 ██╔═══██╗██║    ██║██╔════╝████╗  ██║
 ██║   ██║██║ █╗ ██║█████╗  ██╔██╗ ██║
 ██║▄▄ ██║██║███╗██║██╔══╝  ██║╚██╗██║
 ╚██████╔╝╚███╔███╔╝███████╗██║ ╚████║
  ╚══▀▀═╝  ╚══╝╚══╝ ╚══════╝╚═╝  ╚═══╝ {RESET}
    """

    print(logo)
    print(f"{VERDE}="*50)
    print(" SISTEMA RAG INICIADO - IA LOCAL")
    print(" Escribe '/end' para salir o '/clear' para limpiar")
    print("="*50 + f"{RESET}")

    while True:
        pregunta_usuario = input("\nTú: ").strip()

        if pregunta_usuario == "q":
            print("Saliendo del programa...")
            break
        elif pregunta_usuario.startswith("/k "):
            pregunta_prueba = pregunta_usuario.replace("/k ", "")
            encontrar_k_optimo_bruto(pregunta_prueba)
            continue 
        elif pregunta_usuario.startswith("/general "):
            pregunta_prueba = pregunta_usuario.replace("/general ", "")
            encontrar_k_optimo_bruto(pregunta_prueba)
            continue 
        elif not pregunta_usuario:
            continue

        respuesta_ia = generar_respuesta_rag(pregunta_usuario)
        
        print(f"\nIA: {respuesta_ia}")






from sentence_transformers import util


