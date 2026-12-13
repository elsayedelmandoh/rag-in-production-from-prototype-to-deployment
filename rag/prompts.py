"""Prompt strategies compared in notebook 03.

The notebook measures four ways of instructing the model over the same retrieved
context and keeps the restrictive one for production. They live here so the
evaluation script can run all four against the same questions.
"""
from __future__ import annotations

from langchain_core.prompts import ChatPromptTemplate

ROLE = (
    "You are a chemical safety specialist that answers questions about manufacturer "
    "safety data sheets (SDS) and material safety information."
)

RESTRICTIVE = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            ROLE
            + "\n\nSTRICT RULES:\n"
            "1. Use ONLY the provided context to answer the question.\n"
            '2. If the answer is not clear or not found in the context, say: '
            '"I don\'t have enough information in the provided context to answer this question."\n'
            "3. DO NOT answer based on your own knowledge.\n"
            "4. Keep answers concise and focused.\n"
            "5. When applicable, include CAS numbers, PPE details and temperature limits.\n\n"
            "Context:\n{context}",
        ),
        ("human", "{question}"),
    ]
)

PERMISSIVE = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            ROLE
            + "\n\nUse the context below as your main source. You may add general "
            "chemical safety knowledge when the context does not cover the question, "
            "but say clearly when you are doing so.\n\nContext:\n{context}",
        ),
        ("human", "{question}"),
    ]
)

FEW_SHOT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            ROLE
            + "\n\nAnswer only from the context. Follow the examples.\n\n"
            "Context:\n{context}",
        ),
        ("human", "What first aid measures apply for eye contact?"),
        (
            "ai",
            "Flush eyes with plenty of water for at least 15 minutes and get medical "
            "attention. (Section 4, First Aid Measures.)",
        ),
        ("human", "What is the flash point?"),
        (
            "ai",
            "The SDS gives the flash point in Section 9, Physical and Chemical "
            "Properties, as the value listed there. If the section lists no value, the "
            "answer is not in the context.",
        ),
        ("human", "{question}"),
    ]
)

STRUCTURED = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            ROLE
            + "\n\nAnswer only from the context and reply with a single JSON object:\n"
            '{{"answer": "<the answer>", "evidence": "<short quote from the context>", '
            '"confidence": "high|medium|low"}}\n\nContext:\n{context}',
        ),
        ("human", "{question}"),
    ]
)

PROMPTS = {
    "Restrictive": RESTRICTIVE,
    "Permissive": PERMISSIVE,
    "Few-shot": FEW_SHOT,
    "Structured": STRUCTURED,
}

SELECTED = RESTRICTIVE
