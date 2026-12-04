from google import genai
from getpass import getpass

# Gemini model configuration
MODEL_NAME = "gemini-3.5-flash"

# Secure API key input
# Never hardcode or commit the actual API key.
api_key = getpass("Enter your Gemini API key: ")

# Initialize the Gemini API client
client = genai.Client(api_key=api_key)