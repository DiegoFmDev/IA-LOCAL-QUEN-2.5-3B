# Fragmento del experimento de K-óptimo con sentence-transformers.
# No es un script autónomo: usa df_chunks y llm definidos en rag.py.
# Se conserva como respaldo del parcial, no se ejecuta solo.

from sentence_transformers import SentenceTransformer, util
import torch

# Cargar modelo de embeddings (Metodología Transformers)
embedder = SentenceTransformer('paraphrase-multilingual-MiniLM-L12-v2')
textos_corpus = df_chunks['Contenido'].tolist()
corpus_embeddings = embedder.encode(textos_corpus, convert_to_tensor=True)

# 3.2 Código para determinar el K-Tops óptimo
def calcular_k_optimo_transformers(pregunta, umbral_similitud=0.5):
    """
    Calcula el K óptimo contando cuántos chunks superan un umbral de relevancia semántica.
    """
    q_emb = embedder.encode(pregunta, convert_to_tensor=True)
    # Buscamos hasta 10 opciones iniciales
    resultados = util.semantic_search(q_emb, corpus_embeddings, top_k=10)[0]
    
    k_optimo = 0
    for res in resultados:
        if res['score'] >= umbral_similitud:
            k_optimo += 1
        else:
            break # Si el score cae por debajo del umbral, detenemos el conteo
            
    # Garantizar al menos 1 contexto si el umbral es muy estricto
    k_optimo = max(1, k_optimo)
    print(f"K-Tops Óptimo calculado: {k_optimo} chunks.")
    return k_optimo, resultados[:k_optimo]

# 3.1 Generar IA que responda a partir de los chunks
pregunta_examen = "¿Cuáles son los hábitos que fomentan la victoria privada?"
k_ideal, hits = calcular_k_optimo_transformers(pregunta_examen)

# Armar el contexto recuperado
contexto_recuperado = "\n\n".join([textos_corpus[hit['corpus_id']] for hit in hits])

prompt_transformers = f"Basado únicamente en este texto:\n{contexto_recuperado}\n\nResponde a la pregunta: {pregunta_examen}\nRespuesta:"

respuesta_ia = llm(prompt_transformers, max_tokens=300)
print("\n--- RESPUESTA IA (TRANSFORMERS) ---")
print(respuesta_ia['choices'][0]['text'])