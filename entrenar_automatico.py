"""
Script de Entrenamiento AUTOMÁTICO - VERSIÓN CORREGIDA
- Carga dataset de motos
- Entrena el modelo con LoRA (rápido y eficiente)
- Guarda modelo entrenado
- TODO AUTOMÁTICO - Solo ejecutar y esperar
"""

import os
import json
import torch
from datetime import datetime
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    TrainingArguments,
    Trainer,
    DataCollatorForLanguageModeling
)
from datasets import Dataset
from peft import (
    LoraConfig,
    get_peft_model,
    TaskType,
    prepare_model_for_kbit_training
)

print("="*80)
print("🚀 ENTRENAMIENTO AUTOMÁTICO DE MECANICGPT")
print("="*80)
print(f"\nInicio: {datetime.now().strftime('%H:%M:%S')}")
print("\n⏱️  Tiempo estimado: 20-25 minutos")
print("💻 Esto depende de tu PC (GPU = más rápido)\n")
print("="*80)

# ============================================================================
# CONFIGURACIÓN
# ============================================================================

MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"
DATASET_FILE = "dataset_motos_entrenamiento.json"
OUTPUT_DIR = "./modelo_entrenado_motos"
LORA_DIR = "./modelo_lora_motos"

SYSTEM_PROMPT = (
    "Eres 'MecánicoGPT', experto en motos. Respondes en español, "
    "paso a paso, con preguntas de diagnóstico si faltan datos. "
    "Si algo puede ser peligroso, advierte y sugiere llevar al taller."
)

print("\n📋 CONFIGURACIÓN:")
print(f"   • Modelo base: {MODEL_ID}")
print(f"   • Dataset: {DATASET_FILE}")
print(f"   • Salida: {OUTPUT_DIR}")
print(f"   • Método: LoRA (entrenamiento eficiente)")

# ============================================================================
# PASO 1: Cargar Dataset
# ============================================================================

print("\n" + "─"*80)
print("📚 PASO 1/5: Cargando dataset...")

# Buscar el archivo dataset (puede tener diferentes nombres)
dataset_files = [
    "dataset_motos_entrenamiento.json",
    "dataset_entrenamiento.json",
    "dataset_motos.json"
]

dataset_path = None
for file in dataset_files:
    if os.path.exists(file):
        dataset_path = file
        DATASET_FILE = file
        break

if not dataset_path:
    print(f"\n❌ ERROR: No se encuentra ningún archivo de dataset")
    print("   Archivos buscados:", ", ".join(dataset_files))
    print("   Asegúrate de que el archivo esté en la misma carpeta.")
    exit(1)

with open(dataset_path, 'r', encoding='utf-8') as f:
    data = json.load(f)

print(f"✓ Dataset cargado: {len(data)} ejemplos")

# Mostrar algunos ejemplos
print("\n📝 Muestra de ejemplos:")
for i, ejemplo in enumerate(data[:3]):
    print(f"\n  Ejemplo {i+1}:")
    print(f"    P: {ejemplo['instruction'][:60]}...")
    print(f"    R: {ejemplo['response'][:60]}...")

# ============================================================================
# PASO 2: Preparar datos para entrenamiento
# ============================================================================

print("\n" + "─"*80)
print("🔧 PASO 2/5: Preparando datos...")

def format_instruction(sample):
    """Formatea cada ejemplo en el formato del modelo"""
    return (
        f"<|im_start|>system\n{SYSTEM_PROMPT}<|im_end|>\n"
        f"<|im_start|>user\n{sample['instruction']}<|im_end|>\n"
        f"<|im_start|>assistant\n{sample['response']}<|im_end|>"
    )

# Preparar textos
texts = [format_instruction(item) for item in data]

# Crear dataset de Hugging Face
dataset = Dataset.from_dict({"text": texts})

# Split train/eval (90/10)
dataset = dataset.train_test_split(test_size=0.1, seed=42)

print(f"✓ Datos preparados:")
print(f"   • Entrenamiento: {len(dataset['train'])} ejemplos")
print(f"   • Validación: {len(dataset['test'])} ejemplos")

# ============================================================================
# PASO 3: Cargar modelo base
# ============================================================================

print("\n" + "─"*80)
print("🤖 PASO 3/5: Cargando modelo base...")
print("   (Esto puede tardar 2-3 minutos la primera vez)\n")

tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True)
tokenizer.pad_token = tokenizer.eos_token

# Detectar si hay GPU
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"   Dispositivo detectado: {device.upper()}")

model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID,
    trust_remote_code=True,
    device_map="auto",
    torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32
)

print("✓ Modelo cargado")

# ============================================================================
# PASO 4: Configurar LoRA
# ============================================================================

print("\n" + "─"*80)
print("⚙️  PASO 4/5: Configurando LoRA...")

# Configuración LoRA (entrenamiento eficiente)
lora_config = LoraConfig(
    r=16,                    # Rango de matrices LoRA
    lora_alpha=32,          # Factor de escala
    target_modules=[         # Módulos a entrenar
        "q_proj",
        "k_proj", 
        "v_proj",
        "o_proj"
    ],
    lora_dropout=0.05,
    bias="none",
    task_type=TaskType.CAUSAL_LM
)

# Aplicar LoRA al modelo
model = get_peft_model(model, lora_config)

# Mostrar parámetros entrenables
trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
all_params = sum(p.numel() for p in model.parameters())
trainable_percent = 100 * trainable_params / all_params

print(f"✓ LoRA configurado")
print(f"   • Parámetros totales: {all_params:,}")
print(f"   • Parámetros entrenables: {trainable_params:,}")
print(f"   • Porcentaje entrenable: {trainable_percent:.2f}%")
print(f"   (LoRA solo entrena {trainable_percent:.1f}% = más rápido)")

# ============================================================================
# PASO 5: Tokenizar dataset
# ============================================================================

print("\n" + "─"*80)
print("📝 Tokenizando textos...")

def tokenize_function(examples):
    return tokenizer(
        examples["text"],
        truncation=True,
        max_length=512,
        padding="max_length"
    )

tokenized_dataset = dataset.map(
    tokenize_function,
    batched=True,
    remove_columns=["text"]
)

print("✓ Textos tokenizados")

# ============================================================================
# PASO 6: Configurar entrenamiento
# ============================================================================

print("\n" + "─"*80)
print("🎯 PASO 5/5: Iniciando entrenamiento...")
print("   ⏱️  Esto tomará 15-20 minutos...\n")

# Crear directorio de salida
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Argumentos de entrenamiento - VERSIÓN CORREGIDA
training_args = TrainingArguments(
    output_dir=OUTPUT_DIR,
    num_train_epochs=3,                    # 3 épocas
    per_device_train_batch_size=2,        # Batch pequeño para evitar OOM
    per_device_eval_batch_size=2,
    gradient_accumulation_steps=8,         # Simula batch más grande
    learning_rate=2e-4,
    warmup_steps=50,
    logging_steps=5,
    save_steps=100,
    eval_steps=50,
    eval_strategy="steps",                 # CORREGIDO: era evaluation_strategy
    save_total_limit=2,
    load_best_model_at_end=True,
    metric_for_best_model="loss",
    greater_is_better=False,
    report_to="none",                      # Sin reportes externos
    fp16=torch.cuda.is_available(),        # Usa FP16 si hay GPU
    optim="adamw_torch",
    remove_unused_columns=False,
    push_to_hub=False,
    dataloader_pin_memory=False,           # Evita problemas de memoria
)

# Data collator
data_collator = DataCollatorForLanguageModeling(
    tokenizer=tokenizer,
    mlm=False
)

# Trainer
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_dataset["train"],
    eval_dataset=tokenized_dataset["test"],
    data_collator=data_collator,
)

# ============================================================================
# ENTRENAR
# ============================================================================

print("🔥 ENTRENANDO... (verás el progreso abajo)")
print("="*80 + "\n")

start_time = datetime.now()

try:
    trainer.train()
    
    end_time = datetime.now()
    duration = (end_time - start_time).total_seconds() / 60
    
    print("\n" + "="*80)
    print("✅ ENTRENAMIENTO COMPLETADO")
    print("="*80)
    print(f"⏱️  Tiempo total: {duration:.1f} minutos")
    
except KeyboardInterrupt:
    print("\n\n⚠️  Entrenamiento interrumpido por el usuario")
    print("   Progreso guardado hasta el último checkpoint")
    exit(0)
    
except Exception as e:
    print(f"\n❌ Error durante el entrenamiento: {e}")
    print("\n💡 Posibles soluciones:")
    print("   1. Si es error de memoria: Reduce batch_size en el código")
    print("   2. Si es error de CUDA: El script usará CPU automáticamente")
    print("   3. Revisa que el dataset esté bien formateado")
    exit(1)

# ============================================================================
# GUARDAR MODELO
# ============================================================================

print("\n" + "─"*80)
print("💾 Guardando modelo entrenado...")

try:
    # Guardar adaptador LoRA
    model.save_pretrained(LORA_DIR)
    tokenizer.save_pretrained(LORA_DIR)
    
    print(f"✓ Adaptador LoRA guardado en: {LORA_DIR}")
    
    # Guardar métricas
    metrics = trainer.evaluate()
    with open(os.path.join(OUTPUT_DIR, "metricas.json"), 'w') as f:
        json.dump(metrics, f, indent=2)
    
    print(f"✓ Métricas guardadas en: {OUTPUT_DIR}/metricas.json")
    
except Exception as e:
    print(f"⚠️  Error al guardar: {e}")
    print("   El modelo se entrenó pero puede haber problemas guardándolo")

# ============================================================================
# RESUMEN FINAL
# ============================================================================

print("\n" + "="*80)
print("🎉 ¡ENTRENAMIENTO EXITOSO!")
print("="*80)

print(f"""
📊 RESUMEN:
   • Ejemplos entrenados: {len(data)}
   • Épocas: 3
   • Tiempo: {duration:.1f} minutos
   • Modelo base: {MODEL_ID}
   • LoRA guardado en: {LORA_DIR}
   • Dispositivo usado: {device.upper()}

🚀 CÓMO USAR EL MODELO ENTRENADO:

   OPCIÓN 1 - USANDO EL CHATBOT RAG:
   
   1. Abre: mecanicbot_rag.py
   
   2. Busca la línea:
      MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"
   
   3. Agrega JUSTO DESPUÉS:
      LORA_PATH = "{LORA_DIR}"
   
   4. En la función load_pipe(), después de cargar el modelo, agrega:
      
      # Cargar adaptador LoRA si existe
      if os.path.exists(LORA_PATH):
          from peft import PeftModel
          mdl = PeftModel.from_pretrained(mdl, LORA_PATH)
          print(f"✓ Modelo entrenado cargado desde {{LORA_PATH}}")
   
   5. Ejecuta:
      python mecanicbot_rag.py

   OPCIÓN 2 - PRUEBA RÁPIDA EN TERMINAL:
   
   python
   >>> from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline
   >>> from peft import PeftModel
   >>> 
   >>> tokenizer = AutoTokenizer.from_pretrained("{MODEL_ID}", trust_remote_code=True)
   >>> model = AutoModelForCausalLM.from_pretrained("{MODEL_ID}", trust_remote_code=True, device_map="auto")
   >>> model = PeftModel.from_pretrained(model, "{LORA_DIR}")
   >>> 
   >>> pipe = pipeline("text-generation", model=model, tokenizer=tokenizer)
   >>> resultado = pipe("Mi moto no arranca", max_new_tokens=150)
   >>> print(resultado[0]['generated_text'])

💡 TIPS:
   • El modelo ahora sabe más sobre motos
   • Sigue guardando conversaciones buenas en el chatbot RAG
   • Con más datos puedes re-entrenar
   • Cada entrenamiento mejora el modelo
   • Puedes mover la carpeta '{LORA_DIR}' a otro proyecto

📁 ARCHIVOS GENERADOS:
   • {LORA_DIR}/adapter_config.json - Configuración LoRA
   • {LORA_DIR}/adapter_model.safetensors - Pesos entrenados
   • {OUTPUT_DIR}/metricas.json - Métricas de evaluación

""")

print("="*80)
print(f"Finalizado: {datetime.now().strftime('%H:%M:%S')}")
print("="*80)

print("\n🎯 SIGUIENTE PASO:")
print("   Modifica mecanicbot_rag.py para usar el modelo entrenado")
print("   (Instrucciones arriba en el resumen)")