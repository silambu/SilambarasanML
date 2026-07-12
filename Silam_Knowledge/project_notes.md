# Project Notes: TinyLlama SFT & RAG Journey
1. Fine-tuned TinyLlama via LoRA/QLoRA using active PyTorch CUDA GPU acceleration to learn custom identity data.
2. Compiled llama.cpp for CPU-only execution (AVX2/FMA) after finding out CUDA 13.x drops support for the MX330's Pascal architecture.
3. Fixed llama-cli hallucinations by explicitly wrapping queries in the exact SFT prompt template with newline escapes.
4. Converted the project into a local RAG pipeline using LangChain, Chroma DB, and MiniLM embeddings to handle documents dynamically.
5. Successfully eliminated hallucination risks by grounding the unquantized model weights with strict external context lookups.