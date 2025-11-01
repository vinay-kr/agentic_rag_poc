from langgraph.graph import END, START, StateGraph, MessagesState
from langgraph.prebuilt import tools_condition
from langchain_core.messages import AIMessage
from agents.state_schema import AgentState
from agents.nodes import should_continue
from langgraph.checkpoint.memory import MemorySaver

def build_workflow(retriever_tool, agent, grade_documents, rewrite, generate, out_of_documents, validate_rewrite):
    workflow = StateGraph(MessagesState)

    workflow.add_node("agent", agent)

    def retrieve(state):
        # Use correct key and handle empty dict
        tool_req = state.get("tool_req") or {}
        input_text = tool_req.get("input")

        # Fallback to first message content if input is missing
        if not input_text:
            msgs = state.get("messages", [])
            if msgs and hasattr(msgs[0], "content"):
                input_text = msgs[0].content

        # Safety check: if still no input, return empty response
        if not input_text:
            return {"messages": [AIMessage(content="No input provided for retrieval.")]}

        # Invoke retriever tool
        result = retriever_tool.invoke({"query": input_text})

        # Normalize result to string
        content = getattr(result, "content", result)

        return {"messages": [AIMessage(content=content)]}

    workflow.add_node("retrieve", retrieve)
    workflow.add_node("rewrite", rewrite)
    workflow.add_node("generate", generate)
    workflow.add_node("out_of_documents", out_of_documents)

    workflow.add_edge(START, "agent")
    workflow.add_conditional_edges("agent", 
        should_continue
    )
    workflow.add_conditional_edges("retrieve", grade_documents)
    workflow.add_edge("generate", END)
    workflow.add_edge("rewrite", "agent")
    # Configure memory to persist the state
    checkpointer = MemorySaver()

    return workflow.compile(checkpointer=checkpointer)