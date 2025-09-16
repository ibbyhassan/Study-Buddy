# 🤖 AI Study Buddy

This is a simple AI agent that uses a local Large Language Model (LLM) to answer questions about a document you provide. It's built with Python, LangChain, and OpenAI.

## Prerequisites

Before you begin, you need to have the following installed:
- [Python 3.10+](https://www.python.org/downloads/)
- [UV](https://github.com/astral-sh/uv) (for package management)

## ⚙️ Setup and Installation

1.  **Clone the repository:**
    ```bash
    git clone [https://github.com/ibbyhassan/study-buddy.git](https://github.com/ibbyhassan/study-buddy.git)
    cd study-buddy
    ```

2.  **Install the required libraries:**
    This will install the packages globally on your system's Python installation.
    ```bash
    uv pip install -r requirements.txt
    ```

3.  **Set up your API Key:**
    Create a file named `.env` and add your OpenAI API key to it like this:
    `OPENAI_API_KEY="sk-YourSecretKeyGoesHere"`

4.  **Add your study material:**
    Place your PDF document inside the `data` folder and make sure the `pdf_path` variable in `main.py` matches your filename.

## ▶️ How to Run

1.  Run the application from your terminal:
    ```bash
    python main.py
    ```
2.  Choose a mode (`ask` or `quiz`) and start studying! Type `exit` to quit.