# -----------------------------
# Pure RAG-powered n8n workflow builder (local embeddings only)
# -----------------------------

import json
import ast
import subprocess
import numpy as np
from numpy.linalg import norm
from sentence_transformers import SentenceTransformer

# -----------------------------
# 1. Load local embedding model
# -----------------------------
MODEL = SentenceTransformer('all-MiniLM-L6-v2')
print("✅ Using local SentenceTransformers embeddings.")

# -----------------------------
# 2. Load Allowed Nodes & Base Node Definitions
# -----------------------------
with open("232f1d1a-e30e-4b71-857e-de971118f8e6.txt", "r", encoding="utf-8") as f:
    allowed_src = f.read()
    ALLOWED_NODE_NAMES = ast.literal_eval(allowed_src.split("=", 1)[1].strip())

with open("aaf26a01-f55e-4b29-b131-c24ea28cab52.json", "r", encoding="utf-8") as f:
    base_nodes = json.load(f)

print("✅ Allowed node names loaded:", ALLOWED_NODE_NAMES)
BASE_NODES_MAP = {node["name"]: node for node in base_nodes}

# -----------------------------
# 3. Helper: Chunk text
# -----------------------------
def chunk_text(text, max_chars=2000):
    return [text[i:i+max_chars] for i in range(0, len(text), max_chars)]

# -----------------------------
# 4. Helper: Embed texts (local)
# -----------------------------
def embed_texts(texts):
    all_embeddings = []
    for t in texts:
        chunks = chunk_text(t)
        for chunk in chunks:
            all_embeddings.append(MODEL.encode(chunk))
    return np.array(all_embeddings, dtype="float32")

# -----------------------------
# 5. Precompute Node Embeddings
# -----------------------------
NODE_EMBEDDINGS = {}
for node_name, node_def in BASE_NODES_MAP.items():
    if node_name in ALLOWED_NODE_NAMES:
        desc = node_def.get("description", node_name)
        emb = embed_texts([desc])[0]
        NODE_EMBEDDINGS[node_name] = emb

print(f"✅ Precomputed embeddings for {len(NODE_EMBEDDINGS)} nodes")

# -----------------------------
# 6. Retriever
# -----------------------------
def retrieve_relevant_nodes(query, top_k=5):
    query_vec = embed_texts([query])[0]
    sims = {}
    for node_name, node_vec in NODE_EMBEDDINGS.items():
        sims[node_name] = np.dot(query_vec, node_vec) / (norm(query_vec) * norm(node_vec))
    top_nodes = sorted(sims.items(), key=lambda x: x[1], reverse=True)[:top_k]
    return [name for name, _ in top_nodes]

# -----------------------------
# 7. User Task → Retrieval
# -----------------------------
user_request = "Build a workflow that fetches data from an API, transforms it, and stores in a database."
relevant_nodes = retrieve_relevant_nodes(user_request, top_k=5)
print("🔍 Retrieved relevant nodes:", relevant_nodes)

# -----------------------------
# 8. Build workflow JSON using retrieved nodes
# -----------------------------
workflow_nodes = []
for i, node_name in enumerate(relevant_nodes, start=1):
    node_base = BASE_NODES_MAP[node_name]
    node_params = {p["name"]: p.get("default", None) for p in node_base.get("properties", [])}
    workflow_nodes.append({
        "name": f"Node {i}",
        "type": node_name,
        "parameters": node_params
    })

workflow_json = {
    "name": "RAG Workflow",
    "nodes": workflow_nodes,
    "connections": {},  # optionally build connections if you have logic
    "active": False
}

# -----------------------------
# 9. Save Workflow JSON
# -----------------------------
output_file = "n8n_workflow.json"
with open(output_file, "w", encoding="utf-8") as f:
    json.dump(workflow_json, f, indent=4)

print(f"✅ Workflow saved to {output_file}")

# -----------------------------
# 10. Optional: Auto-import into n8n
# -----------------------------
N8N_PATH = r"C:\Users\raksh\AppData\Roaming\npm\n8n.cmd"

try:
    result = subprocess.run(
        [N8N_PATH, "import:workflow", "--input", output_file],
        check=True,
        capture_output=True,
        text=True
    )
    print("✅ Workflow imported successfully")
    print(result.stdout)
except Exception as e:
    print("⚠️ Could not import workflow into n8n:", e)
