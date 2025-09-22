from dotenv import load_dotenv
load_dotenv()

import os

# Import the graph and the initial state structure from your agent file
from agent import graph, HumanMessage, AIMessage

if not all([os.getenv("SCOPUS_API_KEY"), os.getenv("GEMINI_API_KEY"), os.getenv("PERSIST_DIRECTORY")]):
    print("Warning: Missing one or more required environment variables.")
    exit()


def main():
    """
    The main function for the TUI.
    """
    print("Literature Search Agent")
    print("---")

    # The agent's planner itself handles the user input loop.
    # We just need to kick it off with an initial message.
    initial_prompt = input("What would you like to research today? ")
    
    # Set up the initial state for the graph
    initial_state = {
        "max_attempts": 3,
        "messages": [HumanMessage(content=initial_prompt)]
    }

    # The graph will run until it reaches an END state.
    # The `planner_agent` is designed to print AI messages and get input directly.
    # Other nodes will print their progress.
    for event in graph.stream(initial_state):
        # The `stream` method yields a dictionary with the node name and its output.
        # We can print this to show progress.
        node_name = list(event.keys())[0]
        node_output = event[node_name]
        
        # The planner_agent handles its own printing and input.
        if node_name != 'planner_agent':
            print(f"Executing node: {node_name}...")

    print("\nAgent execution finished.")


if __name__ == "__main__":
    main()
