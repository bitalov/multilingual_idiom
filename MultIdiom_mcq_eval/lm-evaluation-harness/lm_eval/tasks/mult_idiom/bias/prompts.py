"""
MultIdiom Benchmark - Prompt Templates

Each config uses a specific prompt format:

- Default: Context + Question + 4 options
- Reasoning: Context + Meaning hint + Question + 4 options  
- Memorization: Question only (no context) + 4 options
- Bias: Question + 2 options (A/B binary)
"""

# =============================================================================
# SYSTEM INSTRUCTION (shared across all prompts)
# =============================================================================

SYSTEM_INSTRUCTION = "You are tasked with selecting the most appropriate option based on the context provided below."


# =============================================================================
# DEFAULT CONFIG PROMPTS
# Figurative + Literal, Sentence + Dialogue
# =============================================================================

DEFAULT_PROMPT = """
{system_instruction}

Context: {context}

What does the phrase "{idiom}" mean?

Options:
{options}
"""


# =============================================================================
# REASONING CONFIG PROMPTS
# Figurative only, with idiom meaning hint
# =============================================================================

REASONING_PROMPT = """
{system_instruction}

Context: {context}

"{idiom}" means {idiom_meaning}

What does the phrase "{idiom}" mean?

Options:
{options}
"""


# =============================================================================
# MEMORIZATION CONFIG PROMPT
# Figurative only, no context
# =============================================================================

MEMORIZATION_PROMPT = """
{system_instruction}

What is the figurative meaning of "{idiom}"?

Options:
{options}
"""


# =============================================================================
# BIAS CONFIG PROMPT
# ISO split, binary A/B choice
# =============================================================================

BIAS_PROMPT = """
{system_instruction}

What does the phrase "{idiom}" mean?

Options:
{options}
"""


# =============================================================================
# HELPER FUNCTIONS
# =============================================================================

def format_options(choices_str):
    """
    Format choices string into numbered options.
    Input: "A. text1 B. text2 C. text3 D. text4"
    Output: "A. text1\nB. text2\nC. text3\nD. text4"
    """
    import re
    # Split by letter markers and rejoin with newlines
    parts = re.split(r'([A-D]\.)', choices_str)
    formatted = []
    i = 1
    while i < len(parts):
        if parts[i].strip() in ['A.', 'B.', 'C.', 'D.']:
            letter = parts[i].strip()
            text = parts[i + 1].strip() if i + 1 < len(parts) else ''
            formatted.append(f"{letter} {text}")
            i += 2
        else:
            i += 1
    return '\n'.join(formatted)


def build_prompt(template, doc, context_field=None):
    """
    Build a prompt from a template and document.
    
    Args:
        template: Prompt template string
        doc: Document dictionary
        context_field: 'sentence', 'dialogue', or None
    
    Returns:
        Formatted prompt string
    """
    # Get idiom meaning (English only)
    idiom_meaning =  doc.get('idiom_definition', '')
    
    # Build substitution dict
    subs = {
        'system_instruction': SYSTEM_INSTRUCTION,
        'idiom': doc.get('idiom', ''),
        'idiom_meaning': idiom_meaning,
        'options': format_options(doc.get('choices', '')),
    }
    
    # Add context if specified
    if context_field:
        subs['context'] = doc.get(context_field, '')
    
    return template.format(**subs)
