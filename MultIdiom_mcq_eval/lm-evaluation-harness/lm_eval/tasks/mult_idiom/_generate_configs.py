"""
MultIdiom Benchmark - lm-eval Config Generator

Each task gets its own file. Groups only reference task names (not inline definitions).

Configs:
- default: Figurative + Literal, Sentence + Dialogue (4 task types per language)
- reasoning: Figurative only, Sentence + Dialogue with meaning hint (2 task types per language)
- memorization: Figurative only, no context (1 task per language)
- bias: ISO split only, binary A/B choices (1 task per language)
"""

import argparse
import os
import shutil

import yaml
from tqdm import tqdm


# Available languages
LANGUAGES = [
    'Arabic_Egypt', 'Arabic_Morocco', 'Arabic_Syrian', 'Arabic_UAE', 
    'Chinese', 'Indonesia', 'Iranian', 'Japanese', 'Javanese', 
    'Kannada', 'Kazakh', 'Minangkabau', 'Russian', 'Sundanese', 
    'Tamil', 'Telugu', 'Vietnam', 'Yoruba'
]

NAME = "MultIdiom"
VERSION = 0.0
DATASET_PATH = "Almheiri/MultIdiom"


# Config definitions
CONFIG_SPECS = {
    'default': {
        'description': 'Memorization and Reasoning',
        'splits': ['figurative', 'literal'],
        'contexts': ['sentence', 'dialogue'],
        'templates': {
            ('figurative', 'sentence'): {
                'doc_to_text': 'utils_mcq.doc_to_text_default_sentence',
                'doc_to_choice': 'utils_mcq.doc_to_choice_4way',
            },
            ('figurative', 'dialogue'): {
                'doc_to_text': 'utils_mcq.doc_to_text_default_dialogue',
                'doc_to_choice': 'utils_mcq.doc_to_choice_4way',
            },
            ('literal', 'sentence'): {
                'doc_to_text': 'utils_mcq.doc_to_text_default_sentence',
                'doc_to_choice': 'utils_mcq.doc_to_choice_4way',
            },
            ('literal', 'dialogue'): {
                'doc_to_text': 'utils_mcq.doc_to_text_default_dialogue',
                'doc_to_choice': 'utils_mcq.doc_to_choice_4way',
            },
        }
    },
    'reasoning': {
        'description': 'Reasoning Only (with meaning hint)',
        'splits': ['figurative'],
        'contexts': ['sentence', 'dialogue'],
        'templates': {
            ('figurative', 'sentence'): {
                'doc_to_text': 'utils_mcq.doc_to_text_reasoning_sentence',
                'doc_to_choice': 'utils_mcq.doc_to_choice_4way',
            },
            ('figurative', 'dialogue'): {
                'doc_to_text': 'utils_mcq.doc_to_text_reasoning_dialogue',
                'doc_to_choice': 'utils_mcq.doc_to_choice_4way',
            },
        }
    },
    'memorization': {
        'description': 'Memorization Only (no context)',
        'splits': ['figurative'],
        'contexts': [None],
        'templates': {
            ('figurative', None): {
                'doc_to_text': 'utils_mcq.doc_to_text_memorization',
                'doc_to_choice': 'utils_mcq.doc_to_choice_4way',
            },
        }
    },
    'bias': {
        'description': 'Bias Detection (binary choice)',
        'splits': ['iso'],
        'contexts': [None],
        'templates': {
            ('iso', None): {
                'doc_to_text': 'utils_mcq.doc_to_text_bias',
                'doc_to_choice': 'utils_mcq.doc_to_choice_binary',
            },
        }
    },
}


def get_language_key(language):
    return language.lower().replace(' ', '_').replace('(', '').replace(')', '')


def create_template(config_name, split, context, template_spec, output_dir):
    """Create a template YAML file."""
    
    if context:
        template_name = f"_{split}_{context}_template_yaml"
    else:
        template_name = f"_{split}_template_yaml"
    
    template_content = f"""dataset_path: {DATASET_PATH}
output_type: multiple_choice
test_split: {split}
doc_to_text: !function {template_spec['doc_to_text']}
doc_to_target: !function utils_mcq.doc_to_target
doc_to_choice: !function {template_spec['doc_to_choice']}
metric_list:
  - metric: acc
    aggregation: mean 
    higher_is_better: true
metadata:
  version: {VERSION}
"""
    
    template_path = os.path.join(output_dir, template_name)
    with open(template_path, "w", encoding="utf-8") as f:
        f.write(template_content)
    
    return template_name


def write_task_file(task_name, task_alias, template_name, language, output_dir):
    """Create a task YAML file."""
    content = f"""task: {task_name}
task_alias: {task_alias}
include: {template_name}
dataset_name: {language}
"""
    file_path = os.path.join(output_dir, f"_{task_name}.yaml")
    with open(file_path, "w", encoding="utf-8") as f:
        f.write(content)
    return task_name


def write_group_file(group_name, group_alias, task_refs, output_dir):
    """Create a group YAML file that references tasks by name."""
    content = f"""group: {group_name}
group_alias: {group_alias}
aggregate_metric_list:
  metric: acc
  weight_by_size: true
task:
"""
    for ref in task_refs:
        content += f"- {ref}\n"
    
    file_path = os.path.join(output_dir, f"_{group_name}.yaml")
    with open(file_path, "w", encoding="utf-8") as f:
        f.write(content)
    return group_name


def create_language_files(config_name, spec, templates, language, output_dir):
    """Create all YAML files for a single language."""
    
    lang_key = get_language_key(language)
    
    # Name prefix includes config name for non-default configs
    if config_name == 'default':
        name_prefix = f"{NAME}_{lang_key}"
    else:
        name_prefix = f"{NAME}_{config_name}_{lang_key}"
    
    has_multiple_splits = len(spec['splits']) > 1
    has_multiple_contexts = len(spec['contexts']) > 1 and spec['contexts'][0] is not None
    
    if has_multiple_splits and has_multiple_contexts:
        # DEFAULT CONFIG: Language -> Split -> Context
        # Create hierarchy of files
        split_refs = []
        
        for split in spec['splits']:
            context_refs = []
            
            for context in spec['contexts']:
                # Create task file
                task_name = f"{name_prefix}_{split}_{context}"
                task_alias = context.capitalize()
                template_name = templates[(split, context)]
                write_task_file(task_name, task_alias, template_name, language, output_dir)
                context_refs.append(task_name)
            
            # Create split group file
            split_group_name = f"{name_prefix}_{split}"
            split_group_alias = split.capitalize()
            write_group_file(split_group_name, split_group_alias, context_refs, output_dir)
            split_refs.append(split_group_name)
        
        # Create language group file
        write_group_file(name_prefix, language, split_refs, output_dir)
        return name_prefix
    
    elif has_multiple_contexts:
        # REASONING CONFIG: Language -> Context (no split level)
        split = spec['splits'][0]
        context_refs = []
        
        for context in spec['contexts']:
            # Create task file
            task_name = f"{name_prefix}_{context}"
            task_alias = f"{name_prefix.capitalize()} {context.capitalize()}"
            template_name = templates[(split, context)]
            write_task_file(task_name, task_alias, template_name, language, output_dir)
            context_refs.append(task_name)
        
        # Create language group file
        write_group_file(name_prefix, language, context_refs, output_dir)
        return name_prefix
    
    else:
        # MEMORIZATION/BIAS: Single task per language (no groups)
        split = spec['splits'][0]
        context = spec['contexts'][0]
        template_name = templates[(split, context)]
        write_task_file(name_prefix, language, template_name, language, output_dir)
        return name_prefix


def create_main_yaml(config_name, spec, language_refs, output_dir):
    """Create the main MultIdiom.yaml that references all language groups/tasks."""
    
    group_name = NAME if config_name == 'default' else f"{NAME}_{config_name}"
    group_alias = NAME if config_name == 'default' else f"MultIdiom ({config_name.capitalize()})"
    
    content = f"""group: {group_name}
group_alias: {group_alias}
aggregate_metric_list:
  metric: acc
  weight_by_size: true
metadata:
  version: {VERSION}
  description: MultIdiom - {spec['description']}
task:
"""
    for ref in language_refs:
        content += f"- {ref}\n"
    
    file_name = f"_{NAME}.yaml" if config_name == 'default' else f"_{NAME}_{config_name}.yaml"
    file_path = os.path.join(output_dir, file_name)
    with open(file_path, "w", encoding="utf-8") as f:
        f.write(content)
    
    print(f"  Created: {file_path}")


def generate_config(config_name, utils_path, prompts_path):
    """Generate all files for a config."""
    spec = CONFIG_SPECS[config_name]
    output_dir = config_name
    os.makedirs(output_dir, exist_ok=True)
    
    print(f"\n{'='*50}")
    print(f"Config: {config_name}")
    print(f"Description: {spec['description']}")
    print(f"Splits: {spec['splits']}")
    print(f"Contexts: {spec['contexts']}")
    print(f"{'='*50}")
    
    # Copy utils_mcq.py and prompts.py
    shutil.copy(utils_path, os.path.join(output_dir, "utils_mcq.py"))
    print(f"  Copied: utils_mcq.py")
    shutil.copy(prompts_path, os.path.join(output_dir, "prompts.py"))
    print(f"  Copied: prompts.py")
    
    # Create templates
    templates = {}
    for (split, context), template_spec in spec['templates'].items():
        template_name = create_template(config_name, split, context, template_spec, output_dir)
        templates[(split, context)] = template_name
        print(f"  Created: {template_name}")
    
    # Create language files
    language_refs = []
    print(f"  Creating language files...")
    for language in tqdm(LANGUAGES, desc="    Languages"):
        lang_ref = create_language_files(config_name, spec, templates, language, output_dir)
        language_refs.append(lang_ref)
    
    # Create main YAML
    create_main_yaml(config_name, spec, language_refs, output_dir)
    
    # Summary
    file_count = len([f for f in os.listdir(output_dir) if f.endswith(('.yaml', '.py')) or f.endswith('_yaml')])
    print(f"\n  Total files: {file_count}")


def parse_args():
    parser = argparse.ArgumentParser(description="Generate lm-eval configs for MultIdiom")
    parser.add_argument(
        "--configs", 
        nargs="+", 
        default=list(CONFIG_SPECS.keys()),
        choices=list(CONFIG_SPECS.keys()),
        help="Which configs to generate"
    )
    parser.add_argument(
        "--utils_path",
        default="utils_mcq.py",
        help="Path to utils_mcq.py"
    )
    parser.add_argument(
        "--prompts_path",
        default="prompts.py",
        help="Path to prompts.py"
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    
    print("MultIdiom Config Generator")
    print(f"Dataset: {DATASET_PATH}")
    
    for config in args.configs:
        generate_config(config, args.utils_path, args.prompts_path)
    
    print(f"\n{'='*50}")
    print("Done!")
    print(f"{'='*50}")
    print("""
Generated structure (each task/group in separate file):

default/
├── _MultIdiom.yaml                                    # Main group
├── _MultIdiom_arabic_egypt.yaml                       # Language group
├── _MultIdiom_arabic_egypt_figurative.yaml            # Split group  
├── _MultIdiom_arabic_egypt_figurative_sentence.yaml   # Task
├── _MultIdiom_arabic_egypt_figurative_dialogue.yaml   # Task
├── _MultIdiom_arabic_egypt_literal.yaml               # Split group
├── _MultIdiom_arabic_egypt_literal_sentence.yaml      # Task
├── _MultIdiom_arabic_egypt_literal_dialogue.yaml      # Task
├── ... (same for all 18 languages)
├── _figurative_sentence_template_yaml
├── _figurative_dialogue_template_yaml
├── _literal_sentence_template_yaml
├── _literal_dialogue_template_yaml
├── utils_mcq.py
└── prompts.py

reasoning/
├── _MultIdiom_reasoning.yaml                          # Main group
├── _MultIdiom_reasoning_arabic_egypt.yaml             # Language group
├── _MultIdiom_reasoning_arabic_egypt_sentence.yaml    # Task
├── _MultIdiom_reasoning_arabic_egypt_dialogue.yaml    # Task
├── ... (same for all 18 languages)
├── _figurative_sentence_template_yaml
├── _figurative_dialogue_template_yaml
├── utils_mcq.py
└── prompts.py

memorization/
├── _MultIdiom_memorization.yaml                       # Main group
├── _MultIdiom_memorization_arabic_egypt.yaml          # Task
├── ... (18 language tasks)
├── _figurative_template_yaml
├── utils_mcq.py
└── prompts.py

bias/
├── _MultIdiom_bias.yaml                               # Main group
├── _MultIdiom_bias_arabic_egypt.yaml                  # Task
├── ... (18 language tasks)
├── _iso_template_yaml
├── utils_mcq.py
└── prompts.py

Usage:
  lm_eval --tasks MultIdiom --include_path ./default
  lm_eval --tasks MultIdiom_reasoning --include_path ./reasoning
  lm_eval --tasks MultIdiom_arabic_egypt --include_path ./default
  lm_eval --tasks MultIdiom_arabic_egypt_figurative --include_path ./default
  lm_eval --tasks MultIdiom_arabic_egypt_figurative_sentence --include_path ./default
    """)
