import requests
import json

class OllamaClient:
    def __init__(self, base_url="http://localhost:11434"):
        self.base_url = base_url
        self.generate_url = f"{base_url}/api/generate"

    def generate_response(self, prompt: str, system_prompt: str = "", model="llama3"):
        """
        Sends a request to the local Ollama instance with Seed Hardening.
        """
        payload = {
            "model": model,
            "prompt": prompt,
            "system": system_prompt,
            "stream": False,
            "options": {
                "seed": 42,
                "temperature": 0.0  # Maximum determinism for auditing
            }
        }
        
        try:
            response = requests.post(self.generate_url, json=payload)
            response.raise_for_status()
            return response.json().get("response", "")
        except Exception as e:
            return f"Error connecting to Ollama: {str(e)}"
