"""Explicit ONLINE preparation. Runtime uses local paths only."""
from pathlib import Path
from huggingface_hub import snapshot_download
ROOT=Path(__file__).resolve().parents[1]
for name,repo in [("embedding","sentence-transformers/all-MiniLM-L6-v2"),("reranker","cross-encoder/ms-marco-MiniLM-L6-v2")]:
    dest=ROOT/"models"/name
    print("Downloading",repo,"to",dest)
    snapshot_download(repo_id=repo,local_dir=dest,ignore_patterns=["*.h5","*.ot","*.onnx","*.tflite","openvino/*","onnx/*","flax_model.msgpack"])
print("Prepare an instruct/chat GGUF separately as models/model.gguf, or pull an Ollama model. Review model licenses.")
