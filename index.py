import os
from huggingface_hub import hf_hub_download
from llama_cpp import Llama

#import psutil
#import platform
#
# PRINTS PARA SABER LA CAPACIDAD DE LA MAQUINA Y CAMBIAR EL MODELO LLM
#print("CPU:", platform.processor())
#print("Núcleos físicos:", psutil.cpu_count(logical=False))
#print("Núcleos lógicos:", psutil.cpu_count())
#
#print("RAM:", round(psutil.virtual_memory().total/(1024**3),2), "GB")
#print("CPU lógicos:", psutil.cpu_count())

#model_path = hf_hub_download(
#    repo_id="Qwen/Qwen2.5-3B-Instruct-GGUF",
#    filename="qwen2.5-3b-instruct-q4_k_m.gguf",
#    local_dir="./models"
#)

MODEL_PATH = "./models/qwen2.5-3b-instruct-q4_k_m.gguf"
HISTORIAL_FILE = "historial.json"
SYSTEM_PROMPT = ""

def cargar_modelo():
    print("Cargando modelo en memoria...")
    return Llama(
        model_path=MODEL_PATH,
        n_ctx=2048,
        n_threads=4,
        verbose=False
    )

def generar_historial_base():
    return [{"role": "system", "content": SYSTEM_PROMPT}]

HISTORIAL_FILE = "historial.txt"

def guardar_historial(historial):
    """Guarda el historial en formato txt separado por |"""
    with open(HISTORIAL_FILE, "w", encoding="utf-8") as archivo:
        for mensaje in historial:
            rol = mensaje["role"]
            contenido = mensaje["content"]
            archivo.write(f"{rol}|{contenido}\n")

def cargar_historial():
    """Carga el historial desde el txt"""
    if not os.path.exists(HISTORIAL_FILE):
        return generar_historial_base()
    
    historial = []
    try:
        with open(HISTORIAL_FILE, "r", encoding="utf-8") as archivo:
            for linea in archivo:
                linea = linea.strip()
                if "|" not in linea:
                    continue
                rol, contenido = linea.split("|", 1)
                historial.append({"role": rol, "content": contenido})
        
        if len(historial) == 0:
            return generar_historial_base()
            
        return historial
    except Exception:
        return generar_historial_base()
    

def borrar_memoria():
    """Elimina el archivo físico y retorna un historial limpio."""
    if os.path.exists(HISTORIAL_FILE):
        os.remove(HISTORIAL_FILE)
    return generar_historial_base()

def mostrar_menu():
    # Códigos de color para la terminal
    MAGENTA = '\033[95m'
    AMARILLO = '\033[93m'
    RESET = '\033[0m'

    logo_qwen = f"""{MAGENTA}
  ██████╗ ██╗    ██╗███████╗███╗   ██╗
 ██╔═══██╗██║    ██║██╔════╝████╗  ██║
 ██║   ██║██║ █╗ ██║█████╗  ██╔██╗ ██║
 ██║▄▄ ██║██║███╗██║██╔══╝  ██║╚██╗██║
 ╚██████╔╝╚███╔███╔╝███████╗██║ ╚████║
  ╚══▀▀═╝  ╚══╝╚══╝ ╚══════╝╚═╝  ╚═══╝ {RESET}
    """
    
    print(logo_qwen)
    print(f"{AMARILLO}="*50)
    print(" MODELO DE IA LOCAL - V1.0")
    print("\n 1. Nueva conversación")
    print(" 2. Guardar historial")
    print(" 3. Borrar historial")
    print(" q. Salir")
    print("="*50 + f"{RESET}")

def main():
    llm = cargar_modelo()
    historial = cargar_historial()
    mostrar_menu()

    while True:
        pregunta = input("\nTú: ").strip()

        if not pregunta:
            continue

        if pregunta.lower() == "q":
            print("Saliendo del programa...")
            break

        if pregunta == "1":
            historial = generar_historial_base()
            print(">> Nueva conversación iniciada en memoria.")
            continue
        
        if pregunta == "2":
            guardar_historial(historial)
            print(">> Historial guardado correctamente en disco.")
            continue

        if pregunta == "3":
            historial = borrar_memoria()
            print(">> Memoria eliminada por completo.")
            continue

        historial.append({"role": "user", "content": pregunta})
        print("\nPensando...")
        
        try:
            respuesta = llm.create_chat_completion(
                messages=historial,
                temperature=0.7,
                max_tokens=500,
            )
            
            texto = respuesta["choices"][0]["message"]["content"]
            historial.append({"role": "assistant", "content": texto})
            
            guardar_historial(historial)
            
            print(f"\nIA:\n{texto}")
            
        except Exception as e:
            print(f"\n[Error] Hubo un problema al generar la respuesta: {e}")
            historial.pop()

if __name__ == "__main__":
    main()
