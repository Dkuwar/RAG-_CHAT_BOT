import streamlit as st
from collections import defaultdict
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import AIMessage, HumanMessage
from dotenv import load_dotenv

def format_docs(docs):
    """
    Join retrieved document chunks into a single context string for the prompt.
    """
    return "\n\n".join(doc.page_content for doc in docs)

def get_response(question, chat_history, vectordb):
    """
    Generate a response to the user's question based on the chat history and vector database
    """
    load_dotenv()
    llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0.2)
    retriever = vectordb.as_retriever()

    docs = retriever.invoke(question)
    context_text = format_docs(docs)

    prompt = ChatPromptTemplate.from_messages([
        ("system", "You are a chatbot. You'll receive a prompt that includes a chat history and retrieved content from the vectorDB based on the user's question. Your task is to respond to the user's question using the information from the vectordb, relying as little as possible on your own knowledge. If for some reason you don't know the answer for the question, or the question cannot be answered because there's no context, ask the user for more details. Do not invent an answer. Answer the questions from this context: {context}"),
        MessagesPlaceholder(variable_name="chat_history"),
        ("human", "{input}")
    ])

    chain = prompt | llm
    response = chain.invoke({
        "input": question,
        "chat_history": chat_history,
        "context": context_text
    })
    return response.content, docs

def chat(chat_history, vectordb):
    """
    Handle the chat functionality of the application
    """
    user_query = st.chat_input("Ask a question:")
    if user_query is not None and user_query != "":
        response, context = get_response(user_query, chat_history, vectordb)
        chat_history = chat_history + [HumanMessage(content=user_query), AIMessage(content=response)]
        with st.sidebar:
                metadata_dict = defaultdict(list)
                for metadata in [doc.metadata for doc in context]:
                    metadata_dict[metadata['source']].append(metadata['page'])
                for source, pages in metadata_dict.items():
                    st.write(f"Source: {source}")
                    st.write(f"Pages: {', '.join(map(str, pages))}")
    for message in chat_history:
            with st.chat_message("AI" if isinstance(message, AIMessage) else "Human"):
                st.write(message.content)
    return chat_history
