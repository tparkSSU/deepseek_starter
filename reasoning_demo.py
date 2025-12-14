import os
import sys
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

api_key = os.getenv("DEEPSEEK_API_KEY")
if not api_key:
    print("Please set DEEPSEEK_API_KEY in .env")
    sys.exit(1)

client = OpenAI(
    api_key=api_key,
    base_url="https://api.deepseek.com"
)

def main():
    print("DeepSeek Reasoner (CoT) Demo")
    print("This model (deepseek-reasoner) is optimized for math, code, and complex logic.")
    print("-" * 50)

    question = "Solve x specifically where 3x + 5 = 20, but explain your thinking step by step."
    
    print(f"Question: {question}\n")

    try:
        # Note: deepseek-reasoner outputs a 'reasoning_content' field if available,
        # but in the OpenAI compatible API, sometimes it's just part of the content 
        # or handled differently depending on the specific integration.
        # DeepSeek R1 via standard API usually returns the chain of thought.
        
        response = client.chat.completions.create(
            model="deepseek-reasoner",
            messages=[
                {"role": "user", "content": question}
            ],
            stream=False 
        )

        # Depending on the API version, reasoning might be in a different field
        # The documentation suggests it handles it internally or returns it.
        # For standard OpenAI compatibility, we just print the content.
        
        print("Answer:")
        print(response.choices[0].message.content)

    except Exception as e:
        print(f"Error: {e}")

if __name__ == "__main__":
    main()
