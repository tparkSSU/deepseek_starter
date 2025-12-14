import os
import sys
from dotenv import load_dotenv
from openai import OpenAI

# Load environment variables
load_dotenv()

api_key = os.getenv("DEEPSEEK_API_KEY")
if not api_key:
    print("Error: DEEPSEEK_API_KEY not found in environment variables.")
    print("Please copy .env.example to .env and add your API key.")
    sys.exit(1)

# Initialize DeepSeek client
# DeepSeek is OpenAI-compatible, so we use the OpenAI client
client = OpenAI(
    api_key=api_key,
    base_url="https://api.deepseek.com"
)

def main():
    print("DeepSeek Chat (Type 'quit' to exit)")
    print("-" * 50)

    # Conversation history
    messages = [
        {"role": "system", "content": "You are a helpful assistant."}
    ]

    while True:
        try:
            user_input = input("\nYou: ").strip()
            if user_input.lower() in ['quit', 'exit']:
                break
            
            messages.append({"role": "user", "content": user_input})

            # Create a chat completion
            # Using deepseek-chat (DeepSeek-V3)
            stream = client.chat.completions.create(
                model="deepseek-chat",
                messages=messages,
                stream=True  # Streaming for better UX
            )

            print("DeepSeek: ", end="", flush=True)
            full_response = ""
            
            for chunk in stream:
                if chunk.choices[0].delta.content is not None:
                    content = chunk.choices[0].delta.content
                    print(content, end="", flush=True)
                    full_response += content
            print() # Newline after response

            messages.append({"role": "assistant", "content": full_response})

        except KeyboardInterrupt:
            print("\nExiting...")
            break
        except Exception as e:
            print(f"\nError: {e}")

if __name__ == "__main__":
    main()
