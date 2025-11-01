from agents.load_documents import load_and_split_documents
from agents.vectorstore_setup import setup_vectorstore
from agents.nodes import (
    agent_node, 
    grade_documents_node, 
    rewrite_node, 
    generate_node,
    out_of_documents_node,
    validate_rewrite_node
)
from agents.build_graph import build_workflow
from langchain_core.messages import HumanMessage
from langchain_core.runnables import RunnableConfig
from langchain_opentutorial.messages import stream_graph, invoke_graph, random_uuid
from langgraph.errors import GraphRecursionError

# Step 1: Load and split documents
urls = [
    # "https://hbr.org/2021/01/what-you-were-taught-about-happiness-isnt-true",
    # "https://buffer.com/resources/be-happy-today/",
    "https://fourwellness.co/blog/31-simple-wellness-tips-for-healthy-and-happy-living"
]
doc_splits = load_and_split_documents(urls)

# Step 2: Setup vectorstore and retriever tool
retriever_tool = setup_vectorstore(doc_splits)

# Step 3: Build nodes
agent = agent_node
grade_documents = grade_documents_node
rewrite = rewrite_node
generate = generate_node
out_of_documents = out_of_documents_node
validate_rewrite = validate_rewrite_node

# Step 4: Build and compile graph
graph = build_workflow(
    retriever_tool, 
    agent, 
    grade_documents, 
    rewrite, 
    generate,
    out_of_documents,
    validate_rewrite
)


# Step 5: Configure settings (maximum recursion limit, thread_id)
config = RunnableConfig(recursion_limit=5, configurable={"thread_id": random_uuid(), "debug": True})

# Step 6: Run the graph
inputs = {
    "messages": [
        HumanMessage(content="wellness tips for healthy & happy living?")
    ]
}

try:
    # Execute the graph
    invoke_graph(graph, inputs, config, ["agent", "rewrite", "generate"])

except GraphRecursionError as recursion_error:
    print(f"GraphRecursionError: {recursion_error}")