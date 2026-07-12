# SilambarasanML Project

A hybrid, highly-optimized implementation of a **Supervised Learning PEFT (Parameter-Efficient Fine-Tuning)** architecture integrated with a local **RAG (Retrieval-Augmented Generation)** pipeline. This project splits the heavy-lifting workloads between GPU acceleration for training and hardware-vectorized CPU computation for local runtime inference.

---

## 🚀 Key Implementation Milestones

### 1. Hardware-Accelerated Model Fine-Tuning (PEFT)
* **CUDA-Powered Training:** Leveraged PyTorch with active **CUDA GPU acceleration** on an Nvidia MX330 (Pascal architecture) to execute the training loop efficiently.
* **LoRA / QLoRA Integration:** Fine-tuned **TinyLlama** on local custom identity data by injecting low-rank adaptation matrices. Base parametric weights were frozen in a quantized state, keeping VRAM overhead minimal while embedding deep behavioral and identity alignment.

### 2. Native Runtime Compilation & CPU Optimization
* **`llama.cpp` Engine:** Compiled the native C++ inference engine specifically for **CPU-only execution** utilizing **AVX2 and FMA** vector instruction sets.
* *Architectural Workaround:* Transitioned the inference pipeline to optimized CPU instructions after verifying that modern standalone CUDA 13.x compiler toolchains dropped native compilation support for legacy Pascal GPU architectures.

### 3. Inference Stabilization & Guardrails
* Resolved out-of-bounds hallucinations inside the `llama-cli` runtime ecosystem.
* Enforced structural boundaries by wrapping user queries inside the exact **SFT (Supervised Fine-Tuning)** chat template structure, leveraging strict system tokens and newline escapes.

### 4. Semantic Search Infrastructure (RAG)
* Transitioned the architecture into a dynamic, production-ready Retrieval-Augmented Generation framework.
* Orchestrated the data ingestion pipeline using **LangChain**, utilizing local **MiniLM text embeddings** (`all-MiniLM-L6-v2`) to map unstructured text documentation into a local **Chroma DB vector store**.

### 5. Deterministic Grounding
* Successfully eliminated deep-tier hallucination vectors common in small-parameter models.
* Grounded the unquantized model weights by passing dynamically retrieved context blocks directly into the input token window, forcing the model to respond strictly using verified facts.

---

## 🛠️ Environment Reference
* **Runtime Environment:** Python 3.12.0 (Venv)
* **Acceleration Framework:** PyTorch (`torch.cuda.is_available() == True`)
* **Vector Extensions:** AVX2 / FMA Optimized (CPU Inference)
* **Vector Database:** Chroma DB
* **LLM Core:** TinyLlama (PEFT Adapter + RAG Grounding)

---

> ### 🧠 Architecture Takeaway
> This setup balances hybrid compute boundaries: **GPU (CUDA)** handles the training workload to inject custom identity and style, while **CPU (AVX2/FMA)** drives a bounded, deterministic **RAG** pipeline for factual reliability, resulting in an accurate, completely offline AI assistant.
---

TRAINING WITH CUDA:
![img_3.png](img_3.png)
![img.png](img.png)

FINE TUNING RESPONSE:

![img_1.png](img_1.png)

RAG RESPONSE: 

![img_2.png](img_2.png)


