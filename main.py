import random
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate
from langchain.chains import create_retrieval_chain

# --- 1. SETUP ---
load_dotenv()
llm = ChatOpenAI(model="gpt-4o")
pdf_path = "data/tran-commercial-drivers-guide-2023-04.pdf" 
# --- 2. LOAD & PREPARE DOCUMENT ---
print("Loading your document...")
loader = PyPDFLoader(pdf_path)
docs = loader.load()

text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
splits = text_splitter.split_documents(docs)

# --- 3. CREATE VECTORSTORE & RETRIEVER ---
print("Creating the knowledge base...")
vectorstore = FAISS.from_documents(documents=splits, embedding=OpenAIEmbeddings())
retriever = vectorstore.as_retriever()

# --- 4. BUILD THE AI CHAINS ---

# Chain 1: The RAG chain for answering user questions
rag_prompt = ChatPromptTemplate.from_template("""
Answer the following question based only on the provided context.
Provide a detailed, helpful answer.

<context>
{context}
</context>

Question: {input}
""")
rag_chain = create_retrieval_chain(retriever, create_stuff_documents_chain(llm, rag_prompt))

# Chain 2: A chain to generate a question from a document chunk
question_generation_prompt = ChatPromptTemplate.from_template("""
Based on the following context, generate a single, clear, and concise question that a student could be tested on.
Do not answer the question, just generate the question itself.

<context>
{context}
</context>
""")
question_generation_chain = question_generation_prompt | llm

# Chain 3: A chain to evaluate the user's answer
evaluation_prompt = ChatPromptTemplate.from_template("""
You are a helpful study assistant. Your goal is to evaluate a user's answer to a question based on the provided context from a textbook.

First, provide one-word feedback on the user's answer: "Correct", "Partially Correct", or "Incorrect".

Then, on a new line, provide a brief explanation for your feedback.

Finally, on another new line, provide the complete and correct answer based *only* on the provided context.

**Context from the textbook:**
<context>
{context}
</context>

**The Question that was asked:**
{question}

**The User's Answer:**
{user_answer}
""")
evaluation_chain = evaluation_prompt | llm

# --- 5. START THE INTERACTIVE STUDY SESSION ---

print("\n✅ Your Study Buddy is ready!")

while True:
    mode = input("\nChoose your mode: [ask], [quiz], or [exit]: ").lower()

    if mode == 'exit':
        print("Happy studying! Goodbye.")
        break

    # --- ASK MODE ---
    elif mode == 'ask':
        user_question = input("\nAsk me anything about your document: ")
        if user_question:
            response = rag_chain.invoke({"input": user_question})
            print("\nStudy Buddy:", response["answer"])

    # --- QUIZ MODE ---
    elif mode == 'quiz':
        print("\nStarting quiz mode...")
        random_chunk = random.choice(splits)
        
        generated_question_obj = question_generation_chain.invoke({"context": random_chunk.page_content})
        generated_question = generated_question_obj.content
        
        print("\nHere is your question:")
        print(">", generated_question)
        
        user_answer = input("\nYour Answer: ")
        
        print("\n--- Evaluating your answer ---")
        evaluation_result_obj = evaluation_chain.invoke({
            "context": random_chunk.page_content,
            "question": generated_question,
            "user_answer": user_answer
        })
        
        print(evaluation_result_obj.content)

    else:
        print("Invalid mode. Please choose 'ask', 'quiz', or 'exit'.")