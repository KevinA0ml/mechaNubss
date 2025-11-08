"""
MecánicoGPT con RAG + Sistema de Aprendizaje Continuo
- Busca en documentos de motos (RAG)
- Guarda conversaciones buenas para aprender
- Genera dataset para fine-tuning automático
"""

import os
import json
from datetime import datetime
from pathlib import Path
from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline
import chromadb
from chromadb.utils import embedding_functions
from sentence_transformers import SentenceTransformer
import PyPDF2

# ============================================================================
# CONFIGURACIÓN
# ============================================================================

MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"

SYSTEM_PROMPT = (
    "Eres 'MecánicoGPT', experto en motos. Respondes en español, "
    "paso a paso, con preguntas de diagnóstico si faltan datos. "
    "Si algo puede ser peligroso, advierte y sugiere llevar al taller. "
    "Usas la información de manuales y documentos cuando está disponible."
)

# Carpetas del proyecto
DOCS_FOLDER = "documentos_motos"
DATASET_FOLDER = "dataset_aprendizaje"
VECTORDB_FOLDER = "vectordb"
CONVERSACIONES_FILE = os.path.join(DATASET_FOLDER, "conversaciones_buenas.json")

# ============================================================================
# SISTEMA RAG - Búsqueda en Documentos
# ============================================================================

class RAGSystem:
    """Sistema de búsqueda en documentos (RAG)"""
    
    def __init__(self):
        print("🔧 Inicializando sistema RAG...")
        
        # Modelo de embeddings para búsqueda semántica
        self.embedding_model = SentenceTransformer('all-MiniLM-L6-v2')
        
        # Base de datos vectorial
        self.client = chromadb.PersistentClient(path=VECTORDB_FOLDER)
        
        # Crear o cargar colección
        try:
            self.collection = self.client.get_collection("documentos_motos")
            print(f"✓ Colección cargada: {self.collection.count()} documentos")
        except:
            self.collection = self.client.create_collection(
                name="documentos_motos",
                metadata={"description": "Documentos sobre motos"}
            )
            print("✓ Colección creada (vacía)")
    
    def cargar_documentos(self):
        """Carga todos los documentos de la carpeta"""
        docs_folder = Path(DOCS_FOLDER)
        
        if not docs_folder.exists():
            print(f"⚠️  Carpeta {DOCS_FOLDER} no existe")
            return
        
        archivos = list(docs_folder.glob("*.txt")) + list(docs_folder.glob("*.pdf"))
        
        if not archivos:
            print(f"ℹ️  No hay documentos en {DOCS_FOLDER}")
            print(f"   Agrega archivos .txt o .pdf ahí para que el bot los use")
            return
        
        print(f"📚 Cargando {len(archivos)} documentos...")
        
        for archivo in archivos:
            try:
                if archivo.suffix == '.txt':
                    contenido = archivo.read_text(encoding='utf-8')
                elif archivo.suffix == '.pdf':
                    contenido = self._extraer_texto_pdf(archivo)
                else:
                    continue
                
                # Dividir en chunks para mejor búsqueda
                chunks = self._dividir_en_chunks(contenido, max_length=500)
                
                # Agregar a la base de datos
                for i, chunk in enumerate(chunks):
                    doc_id = f"{archivo.stem}_chunk_{i}"
                    embedding = self.embedding_model.encode(chunk).tolist()
                    
                    self.collection.add(
                        ids=[doc_id],
                        embeddings=[embedding],
                        documents=[chunk],
                        metadatas=[{"archivo": archivo.name, "chunk": i}]
                    )
                
                print(f"  ✓ {archivo.name}: {len(chunks)} chunks")
                
            except Exception as e:
                print(f"  ❌ Error con {archivo.name}: {e}")
        
        print(f"✓ Total documentos en DB: {self.collection.count()}")
    
    def _extraer_texto_pdf(self, pdf_path):
        """Extrae texto de un PDF"""
        texto = ""
        with open(pdf_path, 'rb') as file:
            reader = PyPDF2.PdfReader(file)
            for page in reader.pages:
                texto += page.extract_text()
        return texto
    
    def _dividir_en_chunks(self, texto, max_length=500):
        """Divide texto en pedazos manejables"""
        palabras = texto.split()
        chunks = []
        chunk_actual = []
        
        for palabra in palabras:
            chunk_actual.append(palabra)
            if len(' '.join(chunk_actual)) > max_length:
                chunks.append(' '.join(chunk_actual))
                chunk_actual = []
        
        if chunk_actual:
            chunks.append(' '.join(chunk_actual))
        
        return chunks
    
    def buscar(self, pregunta, n_resultados=3):
        """Busca información relevante en los documentos"""
        if self.collection.count() == 0:
            return None
        
        # Generar embedding de la pregunta
        query_embedding = self.embedding_model.encode(pregunta).tolist()
        
        # Buscar documentos similares
        resultados = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=n_resultados
        )
        
        if not resultados['documents'][0]:
            return None
        
        # Combinar los chunks encontrados
        contexto = "\n\n".join(resultados['documents'][0])
        return contexto

# ============================================================================
# SISTEMA DE APRENDIZAJE - Guarda conversaciones buenas
# ============================================================================

class LearningSystem:
    """Sistema que guarda conversaciones para aprender"""
    
    def __init__(self):
        os.makedirs(DATASET_FOLDER, exist_ok=True)
        self.conversaciones = self._cargar_conversaciones()
    
    def _cargar_conversaciones(self):
        """Carga conversaciones guardadas"""
        if os.path.exists(CONVERSACIONES_FILE):
            with open(CONVERSACIONES_FILE, 'r', encoding='utf-8') as f:
                return json.load(f)
        return []
    
    def guardar_conversacion(self, pregunta, respuesta, rating="buena"):
        """Guarda una conversación marcada como buena"""
        conversacion = {
            "timestamp": datetime.now().isoformat(),
            "pregunta": pregunta,
            "respuesta": respuesta,
            "rating": rating
        }
        
        self.conversaciones.append(conversacion)
        
        # Guardar en archivo
        with open(CONVERSACIONES_FILE, 'w', encoding='utf-8') as f:
            json.dump(self.conversaciones, f, ensure_ascii=False, indent=2)
        
        print(f"✓ Conversación guardada. Total: {len(self.conversaciones)}")
    
    def generar_dataset_entrenamiento(self):
        """Genera dataset en formato para fine-tuning"""
        if len(self.conversaciones) < 20:
            return None
        
        # Filtrar solo buenas conversaciones
        buenas = [c for c in self.conversaciones if c['rating'] == 'buena']
        
        # Formato para fine-tuning
        dataset = []
        for conv in buenas:
            dataset.append({
                "instruction": conv['pregunta'],
                "response": conv['respuesta'],
                "input": ""
            })
        
        # Guardar dataset
        dataset_file = os.path.join(DATASET_FOLDER, "dataset_finetuning.json")
        with open(dataset_file, 'w', encoding='utf-8') as f:
            json.dump(dataset, f, ensure_ascii=False, indent=2)
        
        print(f"✓ Dataset generado: {len(dataset)} ejemplos en {dataset_file}")
        return dataset_file
    
    def get_stats(self):
        """Estadísticas del sistema de aprendizaje"""
        total = len(self.conversaciones)
        buenas = len([c for c in self.conversaciones if c['rating'] == 'buena'])
        return {
            "total": total,
            "buenas": buenas,
            "listo_para_entrenar": total >= 50
        }

# ============================================================================
# CHATBOT PRINCIPAL
# ============================================================================

def build_prompt(user_text: str, contexto_rag: str = None) -> str:
    """Construye el prompt con contexto RAG si está disponible"""
    
    system_with_context = SYSTEM_PROMPT
    
    if contexto_rag:
        system_with_context += (
            f"\n\nInformación relevante de los manuales:\n"
            f"---\n{contexto_rag}\n---\n"
            f"Usa esta información para responder si es relevante."
        )
    
    return (
        f"<|im_start|>system\n{system_with_context}<|im_end|>\n"
        f"<|im_start|>user\n{user_text}<|im_end|>\n"
        f"<|im_start|>assistant\n"
    )

def load_pipe():
    """Carga el modelo de lenguaje"""
    print("🤖 Cargando modelo de lenguaje...")
    tok = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True)
    mdl = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        trust_remote_code=True,
        device_map="auto" if os.getenv("CUDA_VISIBLE_DEVICES") else None
    )
    gen = pipeline(
        "text-generation",
        model=mdl,
        tokenizer=tok,
        return_full_text=False
    )
    print("✓ Modelo cargado")
    return gen

# Inicializar sistemas
print("\n" + "="*70)
print("🚀 INICIANDO MECANICOGPT CON RAG + APRENDIZAJE")
print("="*70 + "\n")

rag_system = RAGSystem()
rag_system.cargar_documentos()

learning_system = LearningSystem()
stats = learning_system.get_stats()
print(f"\n📊 Sistema de aprendizaje: {stats['total']} conversaciones guardadas")
print(f"   ({stats['buenas']} marcadas como buenas)")

pipe = load_pipe()

print("\n" + "="*70)
print("✓ SISTEMA LISTO")
print("="*70 + "\n")

# Variable global para guardar última respuesta
ultima_interaccion = {"pregunta": "", "respuesta": ""}

def chat_fn(history, user_input, usar_rag):
    """Función principal del chat"""
    global ultima_interaccion
    
    # Buscar en documentos si RAG está activado
    contexto_rag = None
    info_rag = ""
    
    if usar_rag and rag_system.collection.count() > 0:
        contexto_rag = rag_system.buscar(user_input)
        if contexto_rag:
            info_rag = "\n\n📚 *Información encontrada en manuales*"
    
    # Construir prompt
    prompt = build_prompt(user_input, contexto_rag)
    
    # Generar respuesta
    out = pipe(
        prompt,
        max_new_tokens=250,
        temperature=0.7,
        top_p=0.9,
        do_sample=True,
        repetition_penalty=1.05,
        eos_token_id=pipe.tokenizer.eos_token_id,
    )[0]["generated_text"]
    
    # Agregar info de RAG al final
    respuesta_final = out + info_rag
    
    # Guardar última interacción
    ultima_interaccion = {
        "pregunta": user_input,
        "respuesta": out  # Sin el marcador de RAG
    }
    
    # Actualizar historial
    history = history + [(user_input, respuesta_final)]
    return history, ""

def marcar_buena():
    """Marca la última conversación como buena y la guarda"""
    if ultima_interaccion["pregunta"]:
        learning_system.guardar_conversacion(
            ultima_interaccion["pregunta"],
            ultima_interaccion["respuesta"],
            rating="buena"
        )
        return "✅ ¡Conversación guardada para aprendizaje!"
    return "⚠️ No hay conversación para guardar"

def marcar_mala():
    """Marca la última conversación como mala (no se guarda)"""
    return "👎 Conversación descartada (no se guardará)"

def ver_estadisticas():
    """Muestra estadísticas del sistema de aprendizaje"""
    stats = learning_system.get_stats()
    mensaje = f"""
📊 **ESTADÍSTICAS DE APRENDIZAJE**

• Total conversaciones guardadas: {stats['total']}
• Conversaciones buenas: {stats['buenas']}
• Estado: {'✅ Listo para fine-tuning!' if stats['listo_para_entrenar'] else '⏳ Necesitas al menos 50 conversaciones'}

💡 **Cómo funciona:**
1. Conversa con el bot
2. Si la respuesta es buena → botón "👍 Buena"
3. Con 50+ conversaciones buenas → puedes entrenar el modelo
"""
    return mensaje

def generar_dataset():
    """Genera el dataset para fine-tuning"""
    stats = learning_system.get_stats()
    
    if stats['total'] < 20:
        return f"⚠️ Necesitas al menos 20 conversaciones. Tienes: {stats['total']}"
    
    archivo = learning_system.generar_dataset_entrenamiento()
    if archivo:
        return f"✅ Dataset generado!\n📁 Archivo: {archivo}\n\nAhora puedes usar este dataset para fine-tuning."
    return "❌ Error al generar dataset"

# ============================================================================
# INTERFAZ GRADIO
# ============================================================================

if __name__ == "__main__":
    import gradio as gr
    
    with gr.Blocks(title="MecánicoGPT RAG", theme=gr.themes.Soft()) as demo:
        gr.Markdown("# 🧰 MecánicoGPT con RAG + Aprendizaje Continuo")
        gr.Markdown("""
        **Sistema híbrido que:**
        - 🔍 Busca en tus documentos de motos (RAG)
        - 🧠 Aprende de conversaciones buenas
        - 📚 Genera dataset para fine-tuning
        """)
        
        with gr.Row():
            with gr.Column(scale=3):
                chat = gr.Chatbot(height=400, label="💬 Conversación")
                
                with gr.Row():
                    msg = gr.Textbox(
                        placeholder="Describe el problema de tu moto…",
                        label="Tu mensaje",
                        scale=4
                    )
                    usar_rag = gr.Checkbox(
                        label="Usar RAG",
                        value=True,
                        scale=1
                    )
                
                with gr.Row():
                    enviar_btn = gr.Button("Enviar", variant="primary")
                    clear = gr.Button("Limpiar chat")
                
                gr.Markdown("### 📝 Califica la última respuesta para que aprenda:")
                
                with gr.Row():
                    buena_btn = gr.Button("👍 Buena respuesta", variant="primary")
                    mala_btn = gr.Button("👎 Mala respuesta")
                
                feedback = gr.Textbox(label="Estado", interactive=False)
            
            with gr.Column(scale=1):
                gr.Markdown("### 📊 Sistema de Aprendizaje")
                
                stats_btn = gr.Button("Ver estadísticas")
                stats_output = gr.Markdown()
                
                gr.Markdown("---")
                
                generar_btn = gr.Button("📦 Generar Dataset", variant="secondary")
                dataset_output = gr.Textbox(label="Resultado", interactive=False)
                
                gr.Markdown("---")
                gr.Markdown("""
                **💡 Tips:**
                - Agrega PDFs/TXT en `documentos_motos/`
                - Marca respuestas buenas
                - Con 50+ entrena el modelo
                """)
        
        state = gr.State([])
        
        def respond(user_text, history, usar_rag_val):
            history, empty = chat_fn(history or [], user_text, usar_rag_val)
            return history, empty, history
        
        # Eventos
        enviar_btn.click(respond, [msg, chat, usar_rag], [chat, msg, state])
        msg.submit(respond, [msg, chat, usar_rag], [chat, msg, state])
        clear.click(lambda: ([], "", []), None, [chat, msg, state])
        
        buena_btn.click(marcar_buena, None, feedback)
        mala_btn.click(marcar_mala, None, feedback)
        
        stats_btn.click(ver_estadisticas, None, stats_output)
        generar_btn.click(generar_dataset, None, dataset_output)
    
    print("\n🌐 Abriendo interfaz web en http://localhost:7860")
    print("   Presiona Ctrl+C para detener\n")
    
    demo.launch(server_name="0.0.0.0", server_port=7860)