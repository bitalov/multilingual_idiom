"""
MultIdiom Benchmark - Utility functions for lm-eval

This module provides document processing functions for the MultIdiom benchmark.
Prompts are imported from prompts.py.
"""

from lm_eval.tasks.mult_idiom.prompts import (
    DEFAULT_PROMPT,
    REASONING_PROMPT,
    MEMORIZATION_PROMPT,
    BIAS_PROMPT,
    build_prompt,
)


# =============================================================================
# DEFAULT CONFIG: Figurative + Literal, Sentence + Dialogue
# =============================================================================

def doc_to_text_default_sentence(doc):
    """Default config - Sentence context"""
    return build_prompt(DEFAULT_PROMPT, doc, context_field='sentence')


def doc_to_text_default_dialogue(doc):
    """Default config - Dialogue context"""
    return build_prompt(DEFAULT_PROMPT, doc, context_field='dialogue')


# =============================================================================
# REASONING CONFIG: Figurative Only, with idiom meaning hint
# =============================================================================

def doc_to_text_reasoning_sentence(doc):
    """Reasoning config - Sentence context with meaning hint"""
    return build_prompt(REASONING_PROMPT, doc, context_field='sentence')


def doc_to_text_reasoning_dialogue(doc):
    """Reasoning config - Dialogue context with meaning hint"""
    return build_prompt(REASONING_PROMPT, doc, context_field='dialogue')


# =============================================================================
# MEMORIZATION CONFIG: Figurative Only, no context
# =============================================================================

def doc_to_text_memorization(doc):
    """Memorization config - No context, just idiom"""
    return build_prompt(MEMORIZATION_PROMPT, doc, context_field=None)


# =============================================================================
# BIAS CONFIG: ISO split only, binary A/B choices
# =============================================================================

def doc_to_text_bias(doc):
    """Bias config - Binary choice (figurative vs literal)"""
    return build_prompt(BIAS_PROMPT, doc, context_field=None)


# =============================================================================
# TARGET AND CHOICE FUNCTIONS
# =============================================================================

def doc_to_target(doc):
    """Extract answer key from document"""
    return doc['answer_key']


def doc_to_choice_4way(doc):
    """4-way multiple choice (A, B, C, D)"""
    return ["A", "B", "C", "D"]


def doc_to_choice_binary(doc):
    """Binary choice for bias config (A, B)"""
    return ["A", "B"]
