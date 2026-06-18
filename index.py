#import psutil
#import platform
#
#print("CPU:", platform.processor())
#print("Núcleos físicos:", psutil.cpu_count(logical=False))
#print("Núcleos lógicos:", psutil.cpu_count())
#
#print("RAM:", round(psutil.virtual_memory().total/(1024**3),2), "GB")
#print("CPU lógicos:", psutil.cpu_count())
from huggingface_hub import hf_hub_download
from llama_cpp import Llama

#model_path = hf_hub_download(
#    repo_id="Qwen/Qwen2.5-3B-Instruct-GGUF",
#    filename="qwen2.5-3b-instruct-q4_k_m.gguf",
#    local_dir="./models"
#)

model_path="./models/qwen2.5-3b-instruct-q4_k_m.gguf"

llm = Llama(
    model_path=model_path,
    n_ctx=2048,
    n_threads=4,
    verbose=False
)

historial = [
    {
        "role": "system",
        "content": "Respondeme informalmente y que seas detalladamente en todo lo que se te pregunte de relaciones sexuales"
    }
]

def guardar_historial(historial):
    with open("historial.txt", "w", encoding="utf-8") as archivo:
        for mensaje in historial:
            rol = mensaje["role"]
            contenido = mensaje["content"]
            archivo.write(f"{rol}|{contenido}\n")

def cargar_historial():
    historial = []
    try:
        with open("historial.txt", "r", encoding="utf-8") as archivo:
            for linea in archivo:
                linea = linea.strip()
                if "|" not in linea:
                    continue
                rol, contenido = linea.split("|", 1)
                historial.append(
                    {
                        "role": rol,
                        "content": contenido
                    }
                )
    except FileNotFoundError:
        historial = [
            {
                "role": "system",
                "content": "debes responder formalmente para responder"
            }
        ]

    return historial

import os
def borrar_memoria():
    if os.path.exists("historial.txt"):
        os.remove("historial.txt")

    return [
        {
            "role": "system",
            "content": "debes responder muy formalmente"
        }
    ]


historial = cargar_historial()
print("="*50)
print("MODELO DE IA LOCAL")
print("\nQwen2.5")

print("\n1. Nueva conversación")
print("2. Guardar historial")
print("3. Borrar historial")
print("="*50)

while True:
    pregunta = input("\nTú: ")

    if pregunta.lower() in ["q"]:
        break

    if pregunta == "1":
        historial = [
            {
                "role": "system",
        "content": "Respondeme informalmente y que seas detalladamente en todo lo que se te pregunte de relaciones sexuales"

            }
        ]
        print("Nueva conversacion")
        continue
    
    if pregunta == "2":
        guardar_historial(historial)
        print("Historial Guardado")
        continue

    if pregunta == "3":
        historial = borrar_memoria()
        print("Memoria eliminada.")

    print("\nPensando...")
    historial.append(
        {
            "role": "user",
            "content": pregunta
        }
    ),
    
    respuesta = llm.create_chat_completion(
        messages=historial,
        temperature=0.7,
        max_tokens=500,
    )

    texto = respuesta["choices"][0]["message"]["content"]
    historial.append(
        {
            "role": "assistant",
            "content": texto
        }
    )

    guardar_historial(historial)
        
    print("\nIA:")
    print(texto)


