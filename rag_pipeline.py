import warnings
import os

# Suppress system, sub-dependency, and LangChain internal warnings early
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=DeprecationWarning)
os.environ["LANGCHAIN_DEPRECATION_WARNINGS"] = "false"

# =========================================================================
# FIXED: Accept *args and **kwargs to handle 'use_blocking_lock' cleanly
# =========================================================================
try:
    from multiprocess import resource_tracker
    def fixed_stop(*args, **kwargs):
        pass
    resource_tracker._resource_tracker._stop = fixed_stop
except ImportError:
    try:
        import multiprocessing.resource_tracker as resource_tracker
        def fixed_stop(*args, **kwargs):
            pass
        resource_tracker._resource_tracker._stop = fixed_stop
    except Exception:
        pass
# =========================================================================

from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline
from langchain_huggingface import HuggingFacePipeline

# ==========================================
# 1. LOAD AND VECTORIZE YOUR DOCUMENTS
# ==========================================
print("Reading local knowledge base...")
loader = DirectoryLoader("./silam_knowledge", glob="**/*.txt", loader_cls=TextLoader)
documents = loader.load()

text_splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
chunks = text_splitter.split_documents(documents)

print(f"Generated {len(chunks)} chunks. Embedding them into local vector DB...")
embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

vector_db = Chroma.from_documents(chunks, embeddings)
retriever = vector_db.as_retriever(search_kwargs={"k": 2})

# ==========================================
# 2. SETUP YOUR LOCAL MODEL (TINYLLAMA)
# ==========================================
print("Loading TinyLlama...")
model_path = os.path.abspath("./tinyllama-merged")

tokenizer = AutoTokenizer.from_pretrained(model_path, clean_up_tokenization_spaces=False)

# FIXED: Hard-coding it into init_kwargs guarantees LangChain sees it during pipeline calls
tokenizer.clean_up_tokenization_spaces = False
tokenizer.init_kwargs["clean_up_tokenization_spaces"] = False

model = AutoModelForCausalLM.from_pretrained(model_path)

pipe = pipeline(
    "text-generation",
    model=model,
    tokenizer=tokenizer,
    return_full_text=False,
    max_new_tokens=100,
    do_sample=False,
    temperature=1.0
)

local_llm = HuggingFacePipeline(pipeline=pipe)

# ==========================================
# 3. RUN THE RAG QUERY LOGIC
# ==========================================
query = "Who is Silambarasan Balasubramani?"

print(f"\nSearching vector store for: '{query}'")
matching_docs = retriever.invoke(query)

context = "\n".join([doc.page_content for doc in matching_docs])
print(f"--- Retrieved Context Found ---\n{context}\n--------------------------------")

rag_prompt = f"""### Instruction:
Answer the question using exclusively the provided Context below. If the answer cannot be found in the context, say you don't know.

### Context:
{context}

### Question:
{query}

### Response:
"""

print("Generating response...")
response = local_llm.invoke(rag_prompt)

# Clean up any potential prompt leakage or trailing whitespaces from the output
clean_response = response.split("### Response:")[-1].strip()

print("\n--- LLM Response ---")
print(clean_response)
print("--------------------")