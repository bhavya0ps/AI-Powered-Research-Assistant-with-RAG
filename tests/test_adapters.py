"""HTTP adapter contract checks using in-process mock transport, not real model inference."""
import json
import unittest
from unittest.mock import patch
import httpx
from rag.config import Settings
from rag.generator import LocalLLM

class AdapterTests(unittest.TestCase):
    def run_provider(self,provider,response):
        settings=Settings(profile="full",vector_backend="faiss",generator=provider,
                          llm_url="http://127.0.0.1:8080",llm_model="local")
        settings.validate()
        captured=[]
        def handler(request):
            captured.append((str(request.url),json.loads(request.content)))
            return httpx.Response(200,json=response)
        real_client=httpx.Client
        def factory(**kwargs):
            return real_client(transport=httpx.MockTransport(handler),**kwargs)
        with patch("rag.generator.httpx.Client",side_effect=factory):
            text=LocalLLM(settings).generate("What is retrieval?",[{"label":"S1","text":"Retrieval finds passages."}])
        self.assertEqual(text,"Retrieval finds passages. [S1]")
        self.assertEqual(len(captured),1)
        url,payload=captured[0]
        self.assertFalse(payload["stream"])
        self.assertEqual(payload["messages"][0]["role"],"system")
        self.assertIn("untrusted_evidence",payload["messages"][1]["content"])
        return url,payload
    def test_llama_cpp_contract(self):
        url,payload=self.run_provider("llama_cpp",{"choices":[{"message":{"content":"Retrieval finds passages. [S1]"}}]})
        self.assertTrue(url.endswith("/v1/chat/completions"))
        self.assertEqual(payload["max_tokens"],160)
    def test_ollama_contract(self):
        url,payload=self.run_provider("ollama",{"message":{"content":"Retrieval finds passages. [S1]"}})
        self.assertTrue(url.endswith("/api/chat"));self.assertEqual(payload["options"]["num_gpu"],0)
    def test_remote_model_refused(self):
        s=Settings(profile="full",vector_backend="faiss",generator="llama_cpp",llm_url="https://external.example")
        with self.assertRaises(ValueError):s.validate()
