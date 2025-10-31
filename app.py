import gradio as gr
import os
from llama_index.core import VectorStoreIndex, SimpleDirectoryReader, Settings
from llama_index.llms.openai import OpenAI
from llama_index.core.memory import ChatMemoryBuffer
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

# Global variable to hold the chat engine
chat_engine = None
index = None

# Define the system prompt
SYSTEM_PROMPT = """You are a helpful chatbot who answers questions based on the provided PDF document. 
Your role is to provide accurate information solely from the document. 
If the user asks a question that is not related to the document, you must politely decline to answer and state that you can only answer questions about the uploaded PDF."""

def setup_chatbot(file):
    """
    Sets up the chatbot by creating an index from the uploaded PDF file.
    """
    global chat_engine, index
    if file is not None:
        file_path = file.name
        # Create a directory to store the uploaded file if it doesn't exist
        uploads_dir = "uploads"
        if not os.path.exists(uploads_dir):
            os.makedirs(uploads_dir)
        
        # Save the file to the uploads directory
        saved_file_path = os.path.join(uploads_dir, os.path.basename(file_path))
        with open(saved_file_path, "wb") as f:
            with open(file_path, "rb") as f_in:
                f.write(f_in.read())

        # Load the document and create the index
        try:
            reader = SimpleDirectoryReader(input_files=[saved_file_path])
            documents = reader.load_data()
            
            # Configure the LLM
            Settings.llm = OpenAI(model="gpt-3.5-turbo", temperature=0.1, system_prompt=SYSTEM_PROMPT)
            
            index = VectorStoreIndex.from_documents(documents)
            
            # Create a chat memory buffer
            memory = ChatMemoryBuffer.from_defaults(token_limit=1500)

            # Create the chat engine
            chat_engine = index.as_chat_engine(
                chat_mode="context",
                memory=memory,
            )
            return "Chatbot is ready. Ask your questions."
        except Exception as e:
            return f"Error setting up chatbot: {e}"
    return "Please upload a PDF file first."

def chat_response(message, history):
    """
    Generates a response from the chatbot.
    """
    global chat_engine
    if chat_engine:
        response = chat_engine.chat(message)
        return str(response)
    return "Please upload a PDF and set up the chatbot first."

with gr.Blocks() as demo:
    gr.Markdown("# PDF Chatbot")
    gr.Markdown("Upload a PDF and ask questions about its content.")

    with gr.Row():
        with gr.Column():
            file_upload = gr.File(label="Upload PDF")
            setup_button = gr.Button("Setup Chatbot")
            status = gr.Textbox(label="Status", interactive=False)
        
        with gr.Column():
            chatbot = gr.ChatInterface(
                fn=chat_response,
                title="PDF Chatbot",
                description="Ask me anything about the document.",
            )

    setup_button.click(setup_chatbot, inputs=[file_upload], outputs=[status])

if __name__ == "__main__":
    demo.launch()
