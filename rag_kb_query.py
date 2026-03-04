"""
RAG pipeline using LangChain to query personal_kb.pl (a Prolog logic-programming
knowledge base) for context relevant to the LOGIC-LM paper's problem:
  "Can we use LLMs + symbolic solvers to faithfully answer deductive-reasoning
   questions that pure LLMs struggle with?"

The KB contains Simpsons family facts/rules — exactly the kind of LP (Logic
Programming) representation the LOGIC-LM paper uses as its deductive-reasoning
formulation (§3.1, Table 1).  We:
  1. Parse the .pl file into individual Document chunks (one per fact/rule).
  2. Embed them with OpenAI and index in FAISS.
  3. Retrieve the top-k most relevant chunks for each natural-language question.
  4. Pass question + retrieved KB context to an LLM and print the answer.
"""

import os, sys, textwrap
from pathlib import Path
from dotenv import load_dotenv

from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough

# ── 0. Config ────────────────────────────────────────────────────────────────
ENV_FILE = Path(__file__).parent / ".env"
KB_FILE  = Path(__file__).parent / "personal_kb.pl"
load_dotenv(ENV_FILE)

# ── 1. Parse the Prolog KB into Documents ────────────────────────────────────
def parse_prolog_kb(path: Path) -> list[Document]:
    """
    Split a Prolog KB into one Document per non-blank line (fact or rule).
    Metadata includes the line number and whether it is a fact or a rule.
    """
    docs = []
    for i, raw in enumerate(path.read_text().splitlines(), start=1):
        line = raw.strip()
        if not line:
            continue
        kind = "rule" if ":-" in line else "fact"
        # Strip trailing period for cleaner display, keep original as page_content
        docs.append(Document(
            page_content=line,
            metadata={"source": path.name, "line": i, "kind": kind},
        ))
    return docs

kb_docs = parse_prolog_kb(KB_FILE)
print(f"Loaded {len(kb_docs)} clauses from {KB_FILE.name}\n")

# ── 2. Embed + index ─────────────────────────────────────────────────────────
embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
vectorstore = FAISS.from_documents(kb_docs, embeddings)
retriever   = vectorstore.as_retriever(search_kwargs={"k": 4})

# ── 3. RAG prompt ────────────────────────────────────────────────────────────
SYSTEM = textwrap.dedent("""\
    You are a logical reasoning assistant operating in the style of the
    LOGIC-LM framework (Pan et al., 2023).  You are given a fragment of a
    Prolog knowledge base (facts and rules) retrieved from a personal KB, and
    a natural-language question about family relationships.

    Use ONLY the retrieved KB context to answer.  Show your deductive chain
    step-by-step (mirroring how LOGIC-LM's LP symbolic reasoner would apply
    forward/backward chaining), then state the final answer.

    KB context:
    {context}
""")

prompt = ChatPromptTemplate.from_messages([
    ("system", SYSTEM),
    ("human", "{question}"),
])

llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)

def format_docs(docs: list[Document]) -> str:
    lines = []
    for d in docs:
        lines.append(f"  [{d.metadata['kind']} L{d.metadata['line']}] {d.page_content}")
    return "\n".join(lines)

rag_chain = (
    {"context": retriever | format_docs, "question": RunnablePassthrough()}
    | prompt
    | llm
    | StrOutputParser()
)

# ── 4. Queries relevant to the LOGIC-LM paper's problem ──────────────────────
#   The paper frames deductive-reasoning tasks as:  given facts + rules,
#   prove or disprove a goal query.  These questions mirror that framing.
queries = [
    # Deductive queries the LP engine (Pyke / Prolog) would answer by
    # backward-chaining from the goal through parent/male/female facts.
    "Is Lisa a daughter of Homer?",
    # Multi-hop query: grandparent/2 requires chaining two parent/2 steps.
    # Pure retrieval may miss the abe→homer link; a symbolic solver never would.
    "Who are the grandparents of Bart? Use the grandparent rule and all parent facts.",
    "Is Marge the mother of Maggie?",
    "Who is the father of Homer?",
    "List all sons of Homer and Marge.",
]

print("=" * 70)
print("RAG Queries over personal_kb.pl")
print("(Demonstrating LP-style deductive reasoning with retrieved context)")
print("=" * 70)

for q in queries:
    # Show which KB clauses were retrieved
    retrieved = retriever.invoke(q)
    print(f"\nQ: {q}")
    print("  Retrieved clauses:")
    for d in retrieved:
        print(f"    [{d.metadata['kind']} L{d.metadata['line']}] {d.page_content}")
    answer = rag_chain.invoke(q)
    print(f"  Answer:\n{textwrap.indent(answer, '    ')}")
    print("-" * 70)
