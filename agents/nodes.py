import json
from typing import Any
from langchain_core.messages import HumanMessage, AIMessage
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_ollama.llms import OllamaLLM
from langgraph.graph import END

# Shared LLM instance
model = OllamaLLM(model="llama3.2", temperature=0, streaming=True)

def agent_node(state: dict) -> dict:
    """
    Entry point node that initiates document retrieval for each question.
    Sets up a tool request to search for relevant documents.
    """
    messages = state.get("messages", [])
    if not messages:
        return state
    
    question = messages[0].content
    # Request document retrieval for the question
    new_state = {
        **state, 
        "tool_request": {
            "tool_name": "retrieve_blog_posts",
            "input": question
        }
    }
    return new_state

# Function to decide whether to continue or stop the workflow
def should_continue(state: Any) -> str:
    """
    Flow control node that determines next steps in the workflow.
    Returns:
        - 'retrieve': Route to document retrieval
        - END: Complete the workflow
    """
    messages = state.get('messages', [])
    if not messages:
        return END
        
    last_message = messages[-1]
    
    # Continue to retrieval if we have a tool request or tool calls
    if state.get("tool_request") or getattr(last_message, "tool_calls", None):
        return "retrieve"
        
    # Otherwise end the workflow
    return END

def grade_documents_node(state):
    """Grade retrieved documents for relevance."""
    question = state["messages"][0].content
    docs = state["messages"][-1].content

    # If docs is a list of Document objects, format them
    if isinstance(docs, list):
        formatted_docs = "\n\n".join(
            f"[Doc {i+1}]\n{doc.page_content.strip()}\n(Source: {doc.metadata.get('source', 'unknown')})"
            for i, doc in enumerate(docs)
        )
    else:
        formatted_docs = str(docs)

    prompt = PromptTemplate.from_template("""
    You are a document relevance checker. Determine if the following documents contain any information that could help answer the question.

    Question:
    {question}

    Documents:
    {context}

    Instructions:
    - If ANY document contains relevant information, return: {{"binary_score": "yes"}}
    - If NONE of the documents are relevant, return: {{"binary_score": "no"}}
    - Do NOT include any explanation or extra text.
    - Response MUST be valid JSON.

    Your response:
    """)

    chain = prompt | model | StrOutputParser()
    response = chain.invoke({"context": formatted_docs, "question": question})

    try:
        response = response.strip()
        print(f"LLM Grading Response: {response}")  # Debug
        result = json.loads(response)
        score = result.get("binary_score", "").lower()
        if score not in ["yes", "no"]:
            print(f"Invalid score value: {score}, defaulting to no")
            score = "no"
    except Exception as e:
        print(f"Error parsing response: {e}")
        print(f"Raw response: {response}")
        score = "no"

    return "generate" if score == "yes" else "rewrite"

def rewrite_node(state):
    """Rewrite the question to improve document retrieval."""
    question = state["messages"][0].content.strip()

    prompt = PromptTemplate.from_template("""
    You are a semantic query optimizer for document retrieval.

    Original Question:
    {question}

    Task:
    Rewrite this question to improve document search results by:
    1. Extracting key concepts and essential terms
    2. Including relevant synonyms and related terms
    3. Making the query more specific and focused
    4. Using natural language patterns likely found in documents

    Rules:
    - Do NOT include any explanation or extra text
    - If the question cannot be improved without external knowledge, respond with: I don't know based on the documents

    Rewritten Question:
    """)

    chain = prompt | model | StrOutputParser()
    rewritten = chain.invoke({"question": question}).strip()

    return {"messages": [HumanMessage(content=rewritten)]}

def out_of_documents_node(state):
    state.pop("next_node", None)
    return {
        "messages": [AIMessage(content="I couldn't find any relevant information in the documents, and the question couldn't be rewritten to improve retrieval. It appears to be out of scope.")],
    }

def validate_rewrite_node(state):
    print("validate_rewrite → next_node:", state.get("next_node"))
    return state.get("next_node", "out_of_documents")



def generate_node(state):
    """Generate an answer using only the retrieved documents."""
    question = state["messages"][0].content
    docs = state["messages"][-1].content
    
    prompt = PromptTemplate.from_template("""
        Answer the following question using ONLY the information from the provided documents.
        
        Documents:
        {context}
        
        Question:
        {question}
        
        Instructions:
        - Use ONLY information explicitly stated in the documents
        - Quote or paraphrase the relevant parts of the documents
        - If the documents don't contain the answer, respond with: "I don't know based on the documents"
        - Do not use external knowledge or make assumptions
    """)
    
    chain = prompt | model | StrOutputParser()
    response = chain.invoke({"context": docs, "question": question})
    
    # Always wrap response in AIMessage for consistency
    return {"messages": [AIMessage(content=response)]}