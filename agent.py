import os
import json
import operator
from typing import TypedDict, Annotated, List
import concurrent.futures
import sys
import uuid
import requests
import chromadb
from unstructured.partition.pdf import partition_pdf

from langchain_core.messages import HumanMessage, AIMessage, ToolMessage, SystemMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.graph import StateGraph, END
from langgraph.prebuilt import ToolNode


llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-pro-preview-05-06",
    temperature=0,
    max_retries=2,
    google_api_key=os.getenv("GEMINI_API_KEY")
)

# --- Tools for the Planner Agent ---

def start_literature_search(queries: List[str], relevance_criteria: List[str], collection_name: str):
    """
    Call this function to start the literature search process once the user has approved the plan.
    
    Args:
        queries (List[str]): The final list of search queries.
        relevance_criteria (List[str]): The final list of relevance criteria.
        collection_name (str): The name of the collection to store the results in.
    """
    # This function doesn't actually *do* the search. It's a tool that the planner agent
    # calls. The graph will see that this tool was called and transition to the next state.
    # The parameters will be passed along in the agent state.
    return f"Tool `start_literature_search` called. The literature search will now begin with {len(queries)} queries."

def start_downloading_full_text():
    """
    Call this function to start downloading the full text of the relevant papers.
    """
    return "Tool `start_downloading_full_text` called. The download will now begin."

# The tool node will execute our `start_literature_search` function
tool_node = ToolNode([start_literature_search, start_downloading_full_text])

# --- State Definition ---
class Paper(TypedDict):
    """
    Represents a single paper with its metadata and content.
    """
    title: str
    abstract: str
    link: str
    doi: str
    full_text: str | None

class AgentState(TypedDict):
    """
    Represents the state of the literature search graph.
    """
    queries: List[str]
    relevance_criteria: List[str]
    collection_name: str
    
    # Search process state
    current_query_index: int
    start_index: int
    max_attempts: int
    attempt_count: int
    
    # Data being processed
    papers_in_batch: List[Paper]
    filtered_papers: List[Paper]
    papers_to_download: List[Paper]
    continue_search: bool # Flag from LLM to continue searching current query
    
    # Persistent data
    seen_links: set
    
    # ChromaDB client and collection
    chroma_client: "chromadb.PersistentClient"
    papers_collection: "chromadb.Collection"
    
    # Messages for logging and conversation
    messages: Annotated[list, operator.add]

# --- Utility Functions (replicated from literature_searcher.py) ---

def extract_text(pdf_path):
    """Extract and clean text content from a PDF file using the unstructured library."""
    try:
        elements = partition_pdf(filename=pdf_path)
        texts = [el.text.strip() for el in elements if hasattr(el, "text")]
        combined = "\n\n".join(texts).strip()
        return combined if combined else None
    except Exception as e:
        print(f"Warning: Could not extract text from PDF {pdf_path}: {e}", file=sys.stderr)
        return None

def call_llm(system_prompt, user_prompt_messages, tools=None):
    """Make a call to Google Gemini LLM using LangChain."""
    if tools:
        agent = llm.bind_tools(tools)
    else:
        agent = llm

    messages = [SystemMessage(content=system_prompt)] + [HumanMessage(content=msg) if isinstance(msg, str) else msg for msg in user_prompt_messages]
    
    ai_msg = agent.invoke(messages)
    
    return ai_msg

def get_full_text(doi, link):
    """Download and extract full text from a paper using its DOI, with a manual fallback."""
    from scidownl import scihub_download
    import fitz # PyMuPDF

    save_path = os.path.join(os.getenv("PERSIST_DIRECTORY"), "pdf", doi.replace("/", "_") + ".pdf")
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    
    if not os.path.exists(save_path):
        try:
            print(f"Attempting to automatically download paper: {link}")
            scihub_download(doi, paper_type="doi", out=save_path)
            if not os.path.exists(save_path):
                raise Exception("File not created by scihub_download.")
        except Exception as e:
            print(f"Automatic download failed for {link}: {e}", file=sys.stderr)
            print("\n--- MANUAL ACTION REQUIRED ---")
            print(f"Please manually download the paper from the following URL:")
            print(link)
            print(f"\nAnd save it to this exact path:")
            print(save_path)
            
            while True:
                response = input("Have you saved the file, or should I skip it? (yes/skip): ").lower().strip()
                if response in ["yes", "y"]:
                    if os.path.exists(save_path):
                        print("File found. Proceeding with text extraction.")
                        break
                    else:
                        print(f"Error: File not found at the specified path. Please ensure it is saved correctly.", file=sys.stderr)
                elif response in ["skip", "s"]:
                    print(f"Skipping paper {link}.")
                    return None
                else:
                    print("Invalid input. Please enter 'yes' or 'skip'.")

    # If the file exists (either from automatic or manual download), extract the text.
    if os.path.exists(save_path):
        try:
            return extract_text(save_path)
        except Exception as e:
            print(f"Could not extract text from {save_path}: {e}", file=sys.stderr)
            return None
    else:
        # This case handles when the user skips the download.
        return None

def save_to_bibtex(state: AgentState):
    """
    Saves the filtered, relevant papers to a BibTeX file.
    """
    papers_to_save = state["filtered_papers"]
    collection_name = state["collection_name"]
    
    if not papers_to_save:
        return {"messages": state['messages'] + [HumanMessage(content="No new papers to save in this batch.")]}

    print(f"--- Saving {len(papers_to_save)} new papers to '{collection_name}.bib' ---")
    
    bibtex_entries = []
    for paper in papers_to_save:
        # Simple BibTeX entry generation
        bibtex_key = f"{paper['doi'].split('/')[-1]}"
        entry = f"""@article{{{bibtex_key},
    title = {{{paper['title']}}},
    author = {{}},
    year = {{}},
    journal = {{}},
    volume = {{}},
    number = {{}},
    pages = {{}},
    doi = {{{paper['doi']}}},
    url = {{{paper['link']}}}
}}"""
        bibtex_entries.append(entry)

    with open(f"{collection_name}.bib", "a", encoding="utf-8") as f:
        f.write("\n\n".join(bibtex_entries) + "\n")

    print(f"Appended {len(papers_to_save)} entries to '{collection_name}.bib'.")
    
    return {
        "papers_to_download": state.get("papers_to_download", []) + papers_to_save,
        "messages": state['messages'] + [HumanMessage(content=f"Saved {len(papers_to_save)} papers to BibTeX file.")]
    }

# --- Node Functions ---

def planner_agent(state: AgentState):
    """
    A ReAct-style agent that interacts with the user to create and approve a search plan.
    """
    print("--- Planner Agent: Formulating Search Plan ---")
    
    system_prompt = """You are a research assistant. Your goal is to collaborate with the user to define a literature search plan.

The plan consists of three parts:
1. A list of search queries for the Scopus database.
2. A list of relevance criteria to filter the results.
3. A collection name to store the results in ChromaDB, i.e. cybersecurity_iot.

Your instructions:
- Ask the user what they want to research.
- Ask further clarifying questions until you have enough information.
- Propose an initial plan.
- Ask the user for feedback. You can ask them to approve the plan, or suggest changes to the queries or criteria.
- If the user suggests changes, update the plan and present it again.
- Once the user explicitly approves the plan, you MUST call the `start_literature_search` tool with the final plan details. DO NOT not call it BEFORE you have approval.
- The user's messages will be conversational. You need to interpret their intent. For example, "that looks good" or "let's do it" means approval, but you can ask for a more explicit confirmation if unsure.
"""

    # Call the LLM to get the next action (either a message to the user or a tool call)
    ai_msg = call_llm(system_prompt, state['messages'], tools=[start_literature_search])
    
    # The response from the LLM will be an AIMessage object.
    if ai_msg.tool_calls:
        # The agent wants to call a tool. We return the AIMessage, and the ToolNode will process it.
        return {"messages": [ai_msg]}
    else:
        # The agent wants to say something to the user.
        # We print the message, get user input, and add both to the state to continue the loop.
        print(f"\nAI: {ai_msg.content}")
        user_input = input("You: ")
        return {"messages": [ai_msg, HumanMessage(content=user_input)]}


def initialize_search(state: AgentState):
    """
    Initializes the ChromaDB client and collection for the search.
    This node runs after the planner agent has successfully called the `start_literature_search` tool.
    """
    print("\n--- Initializing Search ---")

    # Find the AIMessage with the tool call that started the search
    tool_call_ai_message = None
    for msg in reversed(state['messages']):
        if isinstance(msg, AIMessage) and msg.tool_calls:
            # Find the specific tool call for start_literature_search
            for tool_call in msg.tool_calls:
                if tool_call['name'] == 'start_literature_search':
                    tool_call_ai_message = msg
                    break
            if tool_call_ai_message:
                break
    
    if not tool_call_ai_message:
        raise ValueError("Search initialization called without a valid `start_literature_search` tool call in the message history.")

    # The arguments are in the tool_calls attribute of the AIMessage
    tool_call = next(tc for tc in tool_call_ai_message.tool_calls if tc['name'] == 'start_literature_search')
    tool_args = tool_call['args']
    queries = tool_args['queries']
    relevance_criteria = tool_args['relevance_criteria']
    collection_name = tool_args['collection_name']

    print(f"Starting search with {len(queries)} queries in collection '{collection_name}'.")

    # Initialize ChromaDB
    chroma_client = chromadb.PersistentClient(path=os.getenv("PERSIST_DIRECTORY"))
    
    # Dummy embedding function for now
    class DummyEmbeddingFunction(chromadb.EmbeddingFunction):
        def __call__(self, input: "chromadb.Documents") -> "chromadb.Embeddings":
            return [[] for _ in input]

    papers_collection = chroma_client.get_or_create_collection(
        name=collection_name,
        embedding_function=DummyEmbeddingFunction()
    )
    
    existing_metadatas = papers_collection.get(include=['metadatas'])['metadatas']
    seen_links = {m['link'] for m in existing_metadatas if 'link' in m}
    
    print(f"Collection '{collection_name}' initialized. Found {len(seen_links)} existing papers.")
    
    return {
        "queries": queries,
        "relevance_criteria": relevance_criteria,
        "collection_name": collection_name,
        "chroma_client": chroma_client,
        "papers_collection": papers_collection,
        "seen_links": seen_links,
        "current_query_index": 0,
        "start_index": 0,
        "attempt_count": 0,
        "messages": state['messages'] + [HumanMessage(content=f"Initialized collection '{collection_name}'.")]
    }

def execute_scopus_search(state: AgentState):
    """
    Executes a single batch search on Scopus for the current query.
    """
    query = state["queries"][state["current_query_index"]]
    start = state["start_index"]
    count = 5 # Batch size
    
    print(f"\n--- Searching Scopus for query '{query}' (start: {start}) ---")
    
    url = 'https://api.elsevier.com/content/search/scopus'
    params = {
        'query': f'{query} AND (DOCTYPE(ar) OR DOCTYPE(cp))',
        'view': 'COMPLETE',
        'start': start,
        'count': count,
        'sort': '-score',
        'apiKey': os.getenv("SCOPUS_API_KEY")
    }

    try:
        resp = requests.get(url, params=params)
        resp.raise_for_status()
    except requests.HTTPError:
        params['view'] = 'STANDARD'
        resp = requests.get(url, params=params)

    data = resp.json()
    entries = data.get('search-results', {}).get('entry', [])
    
    batch_papers = []
    for entry in entries:
        if entry.get('error'):
            continue
            
        doi = entry.get('prism:doi')
        link = f'https://doi.org/{doi}' if doi else entry.get('prism:url')
        
        if not doi or not link:
            continue

        batch_papers.append({
            'title': entry.get('dc:title', ''),
            'abstract': entry.get('dc:description', ''),
            'link': link,
            'doi': doi,
            'full_text': None
        })
            
    print(f"Found {len(batch_papers)} papers in this batch.")
    return {"papers_in_batch": batch_papers, "start_index": start + count, "attempt_count": state['attempt_count'] + 1}

def filter_papers(state: AgentState):
    """
    Filters a batch of papers using the LLM based on relevance criteria and decides whether to continue.
    """
    papers_to_filter = state["papers_in_batch"]
    relevance_criteria = state["relevance_criteria"]
    
    if not papers_to_filter:
        return {"filtered_papers": [], "continue_search": False}

    print(f"--- Filtering {len(papers_to_filter)} papers for relevance ---")
    
    # Create a map of link -> full paper data to reconstruct the object later
    paper_map = {p['link']: p for p in papers_to_filter}
    
    # Prepare a lighter version of the papers for the prompt
    papers_for_prompt = json.dumps([
        {"title": p["title"], "abstract": p["abstract"], "link": p["link"]} 
        for p in papers_to_filter
    ], indent=2)

    filter_system_prompt = f"""You are a research assistant.
Your task is to analyze a batch of papers and determine which ones are relevant based on the provided criteria. You also need to decide if we should continue searching for more papers on this topic.

**Relevance Criteria:**
* {'\n* '.join(relevance_criteria)}

**Your Task:**

1.  **Filter:** Review each paper in the list given. A paper is relevant if it meets the inclusion criteria and none of the exclusion criteria.
2.  **Decide:** Based on the relevance of the papers in this batch, should we fetch more results for the current search query? If you are seeing many relevant papers, it's a good idea to continue. If most are irrelevant, it's probably best to stop and move to the next query.
3.  **Respond:** Return a single JSON object with two keys:
    *   `relevant_links`: A list of just the `link` strings for the papers you identified as relevant.
    *   `search_more`: A boolean value (`true` or `false`) indicating whether to continue searching.

Your entire response must be only the JSON object, with no other text before or after it.
"""

    filter_user_prompt = f"**Papers to Analyze:**\n{papers_for_prompt}"
    print(filter_user_prompt)

    try:
        # We only need one LLM call for the whole batch
        ai_response = call_llm(filter_system_prompt, [filter_user_prompt])
        
        # The LLM can sometimes return the JSON wrapped in markdown fences.
        # We need to extract the raw JSON string.
        content = ai_response.content
        json_start = content.find('{')
        json_end = content.rfind('}') + 1
        
        if json_start == -1 or json_end == 0:
            raise json.JSONDecodeError("No JSON object found in LLM response", content, 0)
            
        json_str = content[json_start:json_end].replace('\n', '').replace(' ', '')
        response_json = json.loads(json_str)
        
        relevant_links = response_json.get("relevant_links", [])
        continue_search = response_json.get("search_more", False)

        # Reconstruct the full paper objects from the map using the returned links
        relevant_papers = [paper_map[link] for link in relevant_links if link in paper_map]

        print(f"Found {len(relevant_papers)} relevant papers in this batch.")
        if not continue_search:
            print("LLM decided to stop searching for the current query.")

        return {"filtered_papers": relevant_papers, "continue_search": continue_search}

    except (json.JSONDecodeError, Exception) as e:
        print(f"Error processing LLM response for filtering: {e}", file=sys.stderr)
        # Default to stopping the search for this query on error
        return {"filtered_papers": [], "continue_search": False}

def save_to_chromadb(state: AgentState):
    """
    Saves the papers with full text to the ChromaDB collection.
    """
    papers_to_save = state["papers_to_download"] # These now have full text
    papers_collection = state["papers_collection"]
    seen_links = state["seen_links"]
    
    if not papers_to_save:
        return {"messages": state['messages'] + [HumanMessage(content="No new papers to save to ChromaDB.")]}

    print(f"--- Saving {len(papers_to_save)} papers with full text to collection '{state['collection_name']}' ---")
    
    newly_added_links = set()
    for paper in papers_to_save:
        link = paper['link']
        if link not in seen_links and paper['full_text']:
            doc_id = str(uuid.uuid4())
            document = f"{paper['title']}\n\n{paper['abstract']}\n\n{paper['full_text']}"
            metadata = {"link": link, "title": paper['title']}
            
            papers_collection.add(ids=[doc_id], documents=[document], metadatas=[metadata])
            newly_added_links.add(link)

    print(f"Added {len(newly_added_links)} unique papers to the database.")
    
    return {
        "seen_links": seen_links.union(newly_added_links),
        "messages": state['messages'] + [HumanMessage(content=f"Saved {len(newly_added_links)} papers to ChromaDB.")]
    }

def download_full_texts(state: AgentState):
    """
    Downloads the full text for the papers marked as relevant.
    """
    papers_to_download = state["papers_to_download"]
    seen_links = state["seen_links"]
    
    # Filter out papers that are already in the database
    papers_that_need_downloading = [p for p in papers_to_download if p['link'] not in seen_links]
    
    if not papers_that_need_downloading:
        print("\n--- No new papers to download. ---")
        # We still need to pass along the previously downloaded papers if any,
        # so we update the state with the original list.
        return {"papers_to_download": papers_to_download}

    print(f"\n--- Downloading full text for {len(papers_that_need_downloading)} new papers ---")
    
    updated_papers = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=5) as executor:
        future_to_paper = {executor.submit(get_full_text, paper['doi'], paper['link']): paper for paper in papers_that_need_downloading}
        for future in concurrent.futures.as_completed(future_to_paper):
            paper = future_to_paper[future]
            try:
                full_text = future.result()
                if full_text:
                    paper['full_text'] = full_text
                    updated_papers.append(paper)
                else:
                    print(f"Could not download or extract text for {paper['link']}", file=sys.stderr)
            except Exception as exc:
                print(f"Error downloading {paper['link']}: {exc}", file=sys.stderr)

    print(f"Successfully downloaded {len(updated_papers)} full texts.")
    
    # Add the newly downloaded papers to the list of all papers to be saved
    # This preserves any papers that were already downloaded in a previous batch
    all_downloaded_papers = [p for p in papers_to_download if p['link'] in seen_links] + updated_papers
    
    return {"papers_to_download": all_downloaded_papers}

# --- Conditional Edges ---

def route_from_planner(state: AgentState):
    """
    Determines the next step after the planner agent has acted.
    If the agent called the `start_literature_search` tool, proceed to the search.
    Otherwise, loop back to the planner agent to continue the conversation.
    """
    last_message = state['messages'][-1]
    if isinstance(last_message, AIMessage) and last_message.tool_calls:
        # The agent has decided to start the search
        return "tool_node"
    # The agent is still conversing with the user
    return "planner_agent"

def should_continue_search(state: AgentState):
    """
    Determines whether to continue with the current query or move to the next one.
    The decision is now primarily driven by the LLM's output.
    """
    # If the last Scopus search returned no results, or the LLM says to stop
    if not state.get("papers_in_batch") or not state.get("continue_search", False):
        return "next_query"
    
    return "continue_query"

def should_start_next_query(state: AgentState):
    """
    Determines if there are more queries to process.
    """
    if state["current_query_index"] + 1 < len(state["queries"]):
        # Prepare for the next query
        next_index = state["current_query_index"] + 1
        print(f"\n--- Moving to query {next_index + 1}/{len(state['queries'])} ---")
        return "continue_queries"
    
    # No more queries left
    print("\n--- All queries processed. Moving to download confirmation. ---")
    return "request_download"

def route_from_downloader(state: AgentState):
    """
    Determines the next step after the downloader agent has acted.
    """
    last_message = state['messages'][-1]
    if isinstance(last_message, AIMessage) and last_message.tool_calls:
        # Check if the correct tool was called
        if any(tc['name'] == 'start_downloading_full_text' for tc in last_message.tool_calls):
            return "tool_node" # This will trigger the download
    
    # If no tool call or the wrong tool, or user said no.
    print("--- User declined download or agent failed. Ending process. ---")
    return END


def downloader_agent(state: AgentState):
    """
    An agent that asks the user for confirmation to download full texts.
    """
    print("--- Downloader Agent: Confirm Full Text Download ---")
    
    num_papers = len(state.get("papers_to_download", []))
    
    if num_papers == 0:
        print("No relevant papers were found to download.")
        return {"messages": state['messages'] + [HumanMessage(content="No papers to download.")]}

    system_prompt = f"""You are a research assistant. You have just completed a literature search and have identified {num_papers} potentially relevant papers.

Your task is to ask the user for permission to download the full text for these papers.

- Inform the user how many papers were found.
- Ask if they want to proceed with downloading the full text.
- If the user says yes (or similar affirmative response), you MUST call the `start_downloading_full_text` tool.
- If the user says no, simply end the conversation with a polite message.
"""

    # The initial message to the user is pre-defined in this case
    initial_message = f"I found {num_papers} relevant papers and saved them to '{state['collection_name']}.bib'. Would you like me to start downloading the full text for them?"
    print(f"\nAI: {initial_message}")
    
    # Get user input
    user_input = input("You: ")
    
    # Add the interaction to the message history
    messages = state['messages'] + [AIMessage(content=initial_message), HumanMessage(content=user_input)]
    
    # Call the LLM to process the user's response
    ai_msg = call_llm(system_prompt, messages, tools=[start_downloading_full_text])
    
    return {"messages": messages + [ai_msg]}

# --- Graph Definition ---

workflow = StateGraph(AgentState)

# Define the nodes
workflow.add_node("planner_agent", planner_agent)
workflow.add_node("tool_node", tool_node)
workflow.add_node("initializer", initialize_search)
workflow.add_node("scopus_searcher", execute_scopus_search)
workflow.add_node("filterer", filter_papers)
workflow.add_node("bibtex_saver", save_to_bibtex)
workflow.add_node("downloader_agent", downloader_agent)
workflow.add_node("full_text_downloader", download_full_texts)
workflow.add_node("chromadb_saver", save_to_chromadb)


# A custom node to handle the transition to the next query
def next_query_node(state: AgentState):
    # This function just wraps the dictionary update
    if should_start_next_query(state) == "continue_queries":
        next_index = state["current_query_index"] + 1
        return {
            "current_query_index": next_index,
            "start_index": 0,
            "attempt_count": 0,
            "messages": state['messages'] + [HumanMessage(content=f"Moving to query {next_index+1}.")]
        }
    return {} # No state change needed if we're moving to the downloader
workflow.add_node("next_query_manager", next_query_node)

# Set the entry point
workflow.set_entry_point("planner_agent")

# Define the main flow
workflow.add_conditional_edges(
    "planner_agent",
    route_from_planner,
    {
        "planner_agent": "planner_agent", # Loop back to continue conversation
        "tool_node": "tool_node"      # Proceed to tool call
    }
)

# This edge is taken after the *initial* `start_literature_search` call
workflow.add_edge("tool_node", "initializer")
workflow.add_edge("initializer", "scopus_searcher")
workflow.add_edge("scopus_searcher", "filterer")
workflow.add_edge("filterer", "bibtex_saver")

# Conditional logic for looping through batches of the *same* query
workflow.add_conditional_edges(
    "bibtex_saver",
    should_continue_search,
    {
        "continue_query": "scopus_searcher",
        "next_query": "next_query_manager",
    }
)

# Conditional logic for moving to the next query or starting the download confirmation
workflow.add_conditional_edges(
    "next_query_manager",
    should_start_next_query,
    {
        "continue_queries": "scopus_searcher",
        "request_download": "downloader_agent"
    }
)

# The downloader agent asks the user for confirmation
workflow.add_conditional_edges(
    "downloader_agent",
    route_from_downloader,
    {
        # If user says yes, the `start_downloading_full_text` tool is called.
        # The ToolNode is configured to handle this call.
        "tool_node": "full_text_downloader",
        END: END
    }
)

# After downloading, save to ChromaDB
workflow.add_edge("full_text_downloader", "chromadb_saver")
workflow.add_edge("chromadb_saver", END)


# Compile the graph
graph = workflow.compile()