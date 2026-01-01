"""
Test script to verify Ollama model connectivity.
"""

import ollama

def test_ollama_connection():
    try:
        # Test connection to the specified host
        client = ollama.Client(host='http://192.168.1.164:11434')
        print("Testing connection to Ollama server at http://192.168.1.164:11434...")

        # Try to list models
        models = client.list()
        print(f"Raw models response: {models}")
        print(f"Models type: {type(models)}")
        if hasattr(models, 'models'):
            model_list = models.models
            print(f"Available models: {[m.model for m in model_list]}")
        else:
            print(f"Unexpected models response format: {models}")
            return

        # Check if qwen3-vl:32b-instruct is available
        model_names = [m.model for m in model_list]
        if 'qwen3-vl:32b-instruct' in model_names:
            print("✓ qwen3-vl:32b-instruct model is available")

            # Test a simple chat
            print("Testing chat with model...")
            response = client.chat(
                model='qwen3-vl:32b-instruct',
                messages=[{'role': 'user', 'content': 'Hello, can you respond with "Ollama is working" if you understand this?'}],
                options={'timeout': 30}
            )
            print(f"Model response: {response['message']['content']}")
            print("✓ Ollama model is working correctly!")
        else:
            print("✗ qwen3-vl:32b-instruct model not found in available models")
            print("Available models:", model_names)

    except Exception as e:
        print(f"✗ Connection failed: {e}")
        print("Possible issues:")
        print("1. Ollama server not running on 192.168.1.164:11434")
        print("2. Firewall blocking connection")
        print("3. Model not loaded on server")
        print("4. Network connectivity issues")

if __name__ == "__main__":
    test_ollama_connection()
