"""
Multilingual Idiom MCQ Evaluation with Proprietary LLMs
Dataset: MultIdiom
Models: OpenAI, Google Gemini
Async + concurrency-safe (limit = 5)

Each task uses a specific prompt format:
- Default: Context + Question + 4 options
- Reasoning: Context + Meaning hint + Question + 4 options  
- Memorization: Question only (no context) + 4 options
- Bias: Question + 2 options (A/B binary)
"""

import os
import json
import argparse
import asyncio
import functools
import ast
from typing import List, Dict, Any
from tqdm import tqdm

from dotenv import load_dotenv
from datasets import load_dataset, get_dataset_config_names, concatenate_datasets

# =========================
# Prompts
# =========================
SYSTEM_PROMPT = """
    "Rules:\n"
    "1. Output only the OPTIONS [A/B/C/D]\n"
    "2. Do not add explanations, comments, or quotation marks. Only the option label [A/B/C]\n"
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

# =========================
# Async / concurrency
# =========================
CONCURRENCY_LIMIT = 15
semaphore = asyncio.Semaphore(CONCURRENCY_LIMIT)

async def run_in_thread(func, *args, **kwargs):
    async with semaphore:
        return await asyncio.to_thread(functools.partial(func, *args, **kwargs))

# =========================
# Prompt construction (MCQ)
# =========================
def build_mcq_prompt(record: Dict[str, Any], task:str, context_field: str = None) -> str:
    """Build MCQ prompt based on task type"""
    idiom = record['idiom']
    choices = record['choices']
    
    if task == 'default':
        context = record[context_field]
        prompt = build_prompt(DEFAULT_PROMPT, record, context_field=context_field)
    elif task == 'reasoning':
        context = record[context_field]
        prompt = build_prompt(REASONING_PROMPT, record, context_field=context_field)
    elif task == 'memorization':
        prompt = build_prompt(MEMORIZATION_PROMPT, record, context_field=None)
    elif task == 'bias':
        prompt = build_prompt(BIAS_PROMPT, record, context_field=None)
    else:
        raise ValueError(f"Unknown task type: {task}")
    return prompt

# =========================
# Checkpoint helpers
# =========================
def get_output_path(model_name: str, task: str) -> str:
    os.makedirs("outputs", exist_ok=True)
    return f"outputs/{model_name.replace('/', '_')}_{task}.json"

def load_checkpoint(path: str):
    if not os.path.exists(path):
        return [], set()
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return data, {x["id"] for x in data}

def save_checkpoint(results: List[Dict], path: str):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

# =========================
# OpenAI evaluator (MCQ)
# =========================
async def evaluate_with_openai(data, model_name, output_path, task):
    from openai import OpenAI
    client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

    results, done_ids = load_checkpoint(output_path)
    print(f"🚀 OpenAI MCQ evaluation: {model_name}")

    async def worker(record, context_field=None):
        # try:
        #     resp = await run_in_thread(
        #         client.chat.completions.create,
        #         model=model_name,
        #         messages=[
        #             {"role": "system", "content": SYSTEM_PROMPT},
        #             {"role": "user", "content": build_mcq_prompt(record, context, data_type)},
        #         ],
        #         temperature=0,
        #         max_tokens=100,
        #     )
        #     prediction = resp.choices[0].message.content.strip()
        try:
            resp = await run_in_thread(
                client.responses.create,
                model=model_name,
                reasoning={"effort": "medium"},
                input=[
                    {
                        "role": "system",
                        "content": SYSTEM_PROMPT
                    },
                    {
                        "role": "user",
                        "content": build_mcq_prompt(record, task, context_field)
                    }
                ],
                # temperature=0,
                # max_output_tokens=100,
            )
    
            # GPT-5 Responses API output parsing
            prediction = resp.output_text.strip()

        except Exception as e:
            print(f"❌ OpenAI error ID={record['id']}: {e}")
            print(prediction)
            prediction = "ERROR"

        gold = record['answer_key']

        results.append(
            {
                "id": record["id"],
                "language": record["language"],
                "idiom": record["idiom"],
                "prediction": prediction,
                "gold": gold,
                "idiom_definition": record.get("idiom_definition"),
                "idiom_definition_non_english": record.get("idiom_definition_non_english"),
                "type": record.get("type"),
                "model": f"openai-{model_name}",
                "context_field": context_field,
                "sentence": record.get("sentence"),
                "dialogue": record.get("dialogue"),
                "prompt": build_mcq_prompt(record, task, context_field),
                "question": record.get("questions"),
                "choices": record.get("choices"),
                "answer_key": record.get("answer_key"),
                "task": task,
            }
        )

        save_checkpoint(results, output_path)
        print(f"✅ DONE ID={record['id']}, {record['language']}, {record['idiom']}, {record['type']} {context_field}, {task}")

    if task in ['default', 'reasoning']:
        tasks = [
            asyncio.create_task(worker(r, context_field='sentence'))
            for r in tqdm(data)
            if r["id"] not in done_ids
        ] + [
            asyncio.create_task(worker(r, context_field='dialogue'))
            for r in tqdm(data)
            if r["id"] not in done_ids
        ]
    else:
        tasks = [
            asyncio.create_task(worker(r))
            for r in tqdm(data)
            if r["id"] not in done_ids
        ]
    await asyncio.gather(*tasks)
    return results

# =========================
# Gemini evaluator (MCQ)
# =========================
async def evaluate_with_gemini(data, model_name, output_path, task):
    import google.generativeai as genai
    from google.generativeai import types

    genai.configure(api_key=os.getenv("GOOGLE_API_KEY"))

    model = genai.GenerativeModel(
        model_name=model_name,
        system_instruction=SYSTEM_PROMPT,
        generation_config=types.GenerationConfig(
            temperature=0,
            # max_output_tokens=10,
        ),
    )

    results, done_ids = load_checkpoint(output_path)
    print(f"🚀 Gemini MCQ evaluation: {model_name}")

    def safe_gemini_text(resp) -> str:
        if not resp.candidates:
            return "ERROR: no candidates"

        # print(resp.candidates)
        candidate = resp.candidates[0]

        # finish_reason 2 = safety / blocked
        if candidate.finish_reason != 1:  # 1 == STOP
            print(candidate)
            return f"BLOCKED: finish_reason={candidate.finish_reason}"

        if not candidate.content or not candidate.content.parts:
            return "ERROR: empty content"

        texts = [
            part.text for part in candidate.content.parts
            if hasattr(part, "text") and part.text
        ]

        return texts[0].strip() if texts else "ERROR: no text"

    async def worker(record, context_field=None):
        try:
            resp = await run_in_thread(
                model.generate_content,
                build_mcq_prompt(record, task, context_field)
            )
            prediction = safe_gemini_text(resp)

        except Exception as e:
            print(f"❌ Gemini error ID={record['id']}: {e}")
            prediction = "ERROR"

        gold = record['answer_key']
        results.append(
            {
                "id": record["id"],
                "language": record["language"],
                "idiom": record["idiom"],
                "prediction": prediction,
                "gold": gold,
                "idiom_definition": record["idiom_definition"],
                "idiom_definition_non_english": record["idiom_definition_non_english"],
                "type": record["type"],
                "model": f"google-{model_name}",
                "context_field": context_field,
                "sentence": record["sentence"],
                "dialogue": record["dialogue"],
                "prompt": build_mcq_prompt(record, task, context_field),
                "question": record["questions"],
                "choices": record["choices"],
                "answer_key": record["answer_key"],
                "task": task,
            }
        )

        save_checkpoint(results, output_path)
        print(f"✅ DONE ID={record['id']}, {record['language']}, {record['idiom']}, {record['type']} {context_field}, {task}")

    if task in ['default', 'reasoning']:
        tasks = [
            asyncio.create_task(worker(r, context_field='sentence'))
            for r in tqdm(data)
            if r["id"] not in done_ids
        ] + [
            asyncio.create_task(worker(r, context_field='dialogue'))
            for r in tqdm(data)
            if r["id"] not in done_ids
        ]
    else:
        tasks = [
            asyncio.create_task(worker(r))
            for r in tqdm(data)
            if r["id"] not in done_ids
        ]
    await asyncio.gather(*tasks)
    return results

# =========================
# Main
# =========================
async def main():
    parser = argparse.ArgumentParser(
        description="MultIdiom Evaluation"
    )
    parser.add_argument(
        "--model_type", choices=["openai", "gemini"], required=True
    )
    parser.add_argument("--model_name", type=str, required=True)
    parser.add_argument(
        "--data_path",
        type=str,
        default="Almheiri/MultIdiom",
        help="HuggingFace dataset name",
    )
    parser.add_argument("--task", type=str, choices=['all', 'default','reasoning', 'memorization', 'bias'], default="all")
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    # Load environment variables, OPENAI_API_KEY, GOOGLE_API_KEY, HF_TOKEN
    load_dotenv()

    if args.task != 'all':

        print("📥 Loading dataset...")
        configs = get_dataset_config_names(args.data_path)

        # Load dataset based on task
        # - default: all_ split
        # - reasoning: figurative split
        # - memorization: figurative split
        # - bias: iso split
        # Additionally concatenate all configs - languages
        if args.task == 'reasoning':
            dataset = concatenate_datasets([
                load_dataset(args.data_path, name=cfg, split='figurative').add_column("language", [cfg]*len(load_dataset(args.data_path, name=cfg, split='figurative')))
                for cfg in configs
            ])
        elif args.task == 'memorization':
            dataset = concatenate_datasets([
                load_dataset(args.data_path, name=cfg, split='figurative').add_column("language", [cfg]*len(load_dataset(args.data_path, name=cfg, split='figurative')))
                for cfg in configs
            ])
        elif args.task == 'bias':
            dataset = concatenate_datasets([
                load_dataset(args.data_path, name=cfg, split='iso').add_column("language", [cfg]*len(load_dataset(args.data_path, name=cfg, split='iso')))
                for cfg in configs
            ])
        else:  # default
            dataset = concatenate_datasets([
                load_dataset(args.data_path, name=cfg, split='all_').add_column("language", [cfg]*len(load_dataset(args.data_path, name=cfg, split='all_')))
                for cfg in configs
            ])
        
        dataset = dataset.add_column("id", [i for i in range(len(dataset))])

        if args.limit:
            dataset = dataset.select(range(args.limit))

        data = [dict(x) for x in dataset]
        output_path = get_output_path(args.model_name, args.task)

        if args.model_type == "openai":
            await evaluate_with_openai(data, args.model_name, output_path, args.task)
        elif args.model_type == "gemini":
            await evaluate_with_gemini(data, args.model_name, output_path, args.task)
    else: # all tasks
        for task in ['default','reasoning', 'memorization', 'bias']:
            print(f"🔄 Starting task: {task}")

            print("📥 Loading dataset...")
            configs = get_dataset_config_names(args.data_path)

            if task == 'reasoning':
                dataset = concatenate_datasets([
                    load_dataset(args.data_path, name=cfg, split='figurative').add_column("language", [cfg]*len(load_dataset(args.data_path, name=cfg, split='iso')))
                    for cfg in configs
                ])
            elif task == 'memorization':
                dataset = concatenate_datasets([
                    load_dataset(args.data_path, name=cfg, split='figurative').add_column("language", [cfg]*len(load_dataset(args.data_path, name=cfg, split='iso')))
                    for cfg in configs
                ])
            elif task == 'bias':
                dataset = concatenate_datasets([
                    load_dataset(args.data_path, name=cfg, split='iso').add_column("language", [cfg]*len(load_dataset(args.data_path, name=cfg, split='iso')))
                    for cfg in configs
                ])
            else:  # default
                dataset = concatenate_datasets([
                    load_dataset(args.data_path, name=cfg, split='all_').add_column("language", [cfg]*len(load_dataset(args.data_path, name=cfg, split='iso')))
                    for cfg in configs
                ])

            dataset = dataset.add_column("id", [i for i in range(len(dataset))])

            if args.limit:
                dataset = dataset.select(range(args.limit))

            data = [dict(x) for x in dataset]
            output_path = get_output_path(args.model_name, task)

            if args.model_type == "openai":
                await evaluate_with_openai(data, args.model_name, output_path, task)
            elif args.model_type == "gemini":
                await evaluate_with_gemini(data, args.model_name, output_path, task)

    print("🎉 MCQ Evaluation complete")

if __name__ == "__main__":
    asyncio.run(main())


## python .\infer_proprietary_llm.py --model_type openai --model_name gpt-5.2-2025-12-11 --task all --limit 5
## python .\infer_proprietary_llm.py --model_type gemini --model_name gemini-2.5-pro --task all --limit 5