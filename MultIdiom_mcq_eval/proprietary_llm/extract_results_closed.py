"""
MultIdiom Results Extractor - Closed Source Models (GPT, Gemini)

Extracts results from JSON files with individual predictions and generates CSV reports.
Different from lm-eval format - each entry has prediction/gold fields.

File naming: {model}_{config}.json (e.g., gpt-5.2-2025-12-11_default.json)

Usage:
    python extract_results_closed.py --results_dir results/closed --output_dir csv_results_closed
    python extract_results_closed.py --results_dir results/closed --config default
"""

import argparse
import json
import os
import glob
import pandas as pd
from pathlib import Path
from collections import defaultdict


# =============================================================================
# Language Resource Ratings
# =============================================================================

RESOURCE_RATINGS = {
    'arabic_egypt': 'Low',
    'arabic_morocco': 'Low', 
    'arabic_syrian': 'Low',
    'arabic_uae': 'Medium',
    'chinese': 'High',
    'indonesia': 'Medium',
    'iranian': 'Low',
    'japanese': 'High',
    'javanese': 'Low',
    'kannada': 'Low',
    'kazakh': 'Low',
    'minangkabau': 'Low',
    'russian': 'High',
    'sundanese': 'Low',
    'tamil': 'Low',
    'telugu': 'Low',
    'vietnam': 'Medium',
    'yoruba': 'Low',
}

LANGUAGE_DISPLAY_NAMES = {
    'arabic_egypt': 'Arabic (Egypt)',
    'arabic_morocco': 'Arabic (Morocco)',
    'arabic_syrian': 'Arabic (Syrian)',
    'arabic_uae': 'Arabic (UAE)',
    'chinese': 'Chinese',
    'indonesia': 'Indonesian',
    'iranian': 'Iranian',
    'japanese': 'Japanese',
    'javanese': 'Javanese',
    'kannada': 'Kannada',
    'kazakh': 'Kazakh',
    'minangkabau': 'Minangkabau',
    'russian': 'Russian',
    'sundanese': 'Sundanese',
    'tamil': 'Tamil',
    'telugu': 'Telugu',
    'vietnam': 'Vietnamese',
    'yoruba': 'Yoruba',
}

# Map from JSON language field to our key
LANGUAGE_KEY_MAP = {
    'Arabic_Egypt': 'arabic_egypt',
    'Arabic_Morocco': 'arabic_morocco',
    'Arabic_Syrian': 'arabic_syrian',
    'Arabic_UAE': 'arabic_uae',
    'Chinese': 'chinese',
    'Indonesia': 'indonesia',
    'Iranian': 'iranian',
    'Japanese': 'japanese',
    'Javanese': 'javanese',
    'Kannada': 'kannada',
    'Kazakh': 'kazakh',
    'Minangkabau': 'minangkabau',
    'Russian': 'russian',
    'Sundanese': 'sundanese',
    'Tamil': 'tamil',
    'Telugu': 'telugu',
    'Vietnam': 'vietnam',
    'Yoruba': 'yoruba',
}

# Languages that have ONLY figurative (no literal split)
FIGURATIVE_ONLY_LANGUAGES = {'vietnam'}

# Languages that have both figurative and literal
LANGUAGES_WITH_LITERAL = [l for l in RESOURCE_RATINGS.keys() if l not in FIGURATIVE_ONLY_LANGUAGES]

# Languages that have bias evaluation (requires ISO split = both figurative and literal)
LANGUAGES_WITH_BIAS = LANGUAGES_WITH_LITERAL

LANGUAGES = list(RESOURCE_RATINGS.keys())


# =============================================================================
# Helper Functions
# =============================================================================

def load_json_results(filepath):
    """Load results from JSON file."""
    with open(filepath, 'r', encoding='utf-8') as f:
        return json.load(f)


def get_model_name_from_file(filepath):
    """Extract model name from filename (e.g., gpt-5.2-2025-12-11_default.json -> gpt-5.2-2025-12-11)."""
    filename = os.path.basename(filepath)
    # Remove .json and split by _config
    name_parts = filename.replace('.json', '').rsplit('_', 1)
    return name_parts[0] if len(name_parts) > 1 else filename.replace('.json', '')


def calculate_accuracy(entries):
    """Calculate accuracy from list of prediction entries."""
    if not entries:
        return None
    correct = sum(1 for e in entries if e['prediction'] == e['gold'])
    return correct / len(entries)


def normalize_language(lang_str):
    """Convert language string from JSON to our key format."""
    return LANGUAGE_KEY_MAP.get(lang_str, lang_str.lower().replace(' ', '_'))


# =============================================================================
# Default Config Extraction
# =============================================================================

def extract_default_results(data, model_name):
    """Extract results for default config (figurative/literal × sentence/dialogue).
    
    Note: Vietnam only has figurative split (no literal).
    """
    
    # Group entries by language, type, context
    grouped = defaultdict(list)
    
    for entry in data:
        lang = normalize_language(entry['language'])
        entry_type = entry.get('type', '')  # figurative or literal
        context = entry.get('context_field', '')  # sentence or dialogue
        
        # Overall by language
        grouped[(lang, 'all', 'all')].append(entry)
        
        # By type
        if entry_type:
            grouped[(lang, entry_type, 'all')].append(entry)
        
        # By context
        if context:
            grouped[(lang, 'all', context)].append(entry)
        
        # By type and context
        if entry_type and context:
            grouped[(lang, entry_type, context)].append(entry)
    
    # Calculate accuracies
    result = {
        'model': model_name,
        'overall': calculate_accuracy(data),
    }
    
    for lang in LANGUAGES:
        # Overall language score
        result[f'{lang}_overall'] = calculate_accuracy(grouped.get((lang, 'all', 'all'), []))
        
        # Figurative scores
        result[f'{lang}_figurative'] = calculate_accuracy(grouped.get((lang, 'figurative', 'all'), []))
        result[f'{lang}_figurative_sentence'] = calculate_accuracy(grouped.get((lang, 'figurative', 'sentence'), []))
        result[f'{lang}_figurative_dialogue'] = calculate_accuracy(grouped.get((lang, 'figurative', 'dialogue'), []))
        
        # Literal scores (Vietnam doesn't have these)
        if lang not in FIGURATIVE_ONLY_LANGUAGES:
            result[f'{lang}_literal'] = calculate_accuracy(grouped.get((lang, 'literal', 'all'), []))
            result[f'{lang}_literal_sentence'] = calculate_accuracy(grouped.get((lang, 'literal', 'sentence'), []))
            result[f'{lang}_literal_dialogue'] = calculate_accuracy(grouped.get((lang, 'literal', 'dialogue'), []))
        else:
            result[f'{lang}_literal'] = None
            result[f'{lang}_literal_sentence'] = None
            result[f'{lang}_literal_dialogue'] = None
        
        # Aggregated context scores
        fig_sent = result[f'{lang}_figurative_sentence']
        fig_dial = result[f'{lang}_figurative_dialogue']
        lit_sent = result[f'{lang}_literal_sentence']
        lit_dial = result[f'{lang}_literal_dialogue']
        
        if lang in FIGURATIVE_ONLY_LANGUAGES:
            result[f'{lang}_sentence'] = fig_sent
            result[f'{lang}_dialogue'] = fig_dial
        else:
            if fig_sent is not None and lit_sent is not None:
                result[f'{lang}_sentence'] = (fig_sent + lit_sent) / 2
            else:
                result[f'{lang}_sentence'] = fig_sent or lit_sent
                
            if fig_dial is not None and lit_dial is not None:
                result[f'{lang}_dialogue'] = (fig_dial + lit_dial) / 2
            else:
                result[f'{lang}_dialogue'] = fig_dial or lit_dial
    
    return result


def create_default_language_csv(all_results, output_dir):
    """Create CSV with per-language breakdown for default config."""
    
    # Table 1: By Context (Sentence vs Dialogue)
    rows_context = []
    for result in all_results:
        row = {'Model': result['model']}
        for lang in LANGUAGES:
            display_name = LANGUAGE_DISPLAY_NAMES[lang]
            row[f'{display_name} - Sentence'] = result.get(f'{lang}_sentence')
            row[f'{display_name} - Dialogue'] = result.get(f'{lang}_dialogue')
        rows_context.append(row)
    
    df_context = pd.DataFrame(rows_context)
    df_context.to_csv(os.path.join(output_dir, 'default_by_context.csv'), index=False)
    
    # Table 2: By Type (Figurative vs Literal)
    rows_type = []
    for result in all_results:
        row = {'Model': result['model']}
        for lang in LANGUAGES:
            display_name = LANGUAGE_DISPLAY_NAMES[lang]
            row[f'{display_name} - Figurative'] = result.get(f'{lang}_figurative')
            if lang not in FIGURATIVE_ONLY_LANGUAGES:
                row[f'{display_name} - Literal'] = result.get(f'{lang}_literal')
        rows_type.append(row)
    
    df_type = pd.DataFrame(rows_type)
    df_type.to_csv(os.path.join(output_dir, 'default_by_type.csv'), index=False)
    
    # Table 3: Full breakdown per language
    rows_full = []
    for result in all_results:
        row = {'Model': result['model'], 'Overall': result.get('overall')}
        for lang in LANGUAGES:
            display_name = LANGUAGE_DISPLAY_NAMES[lang]
            row[f'{display_name}'] = result.get(f'{lang}_overall')
        rows_full.append(row)
    
    df_full = pd.DataFrame(rows_full)
    df_full.to_csv(os.path.join(output_dir, 'default_by_language.csv'), index=False)
    
    print(f"  Created: default_by_context.csv")
    print(f"  Created: default_by_type.csv")
    print(f"  Created: default_by_language.csv")


def create_default_resource_csv(all_results, output_dir):
    """Create CSV grouped by resource rating for default config."""
    
    high = [l for l, r in RESOURCE_RATINGS.items() if r == 'High']
    medium = [l for l, r in RESOURCE_RATINGS.items() if r == 'Medium']
    low = [l for l, r in RESOURCE_RATINGS.items() if r == 'Low']
    
    high_with_literal = [l for l in high if l not in FIGURATIVE_ONLY_LANGUAGES]
    medium_with_literal = [l for l in medium if l not in FIGURATIVE_ONLY_LANGUAGES]
    low_with_literal = [l for l in low if l not in FIGURATIVE_ONLY_LANGUAGES]
    
    def avg_scores(result, langs, suffix):
        scores = [result.get(f'{l}_{suffix}') for l in langs]
        scores = [s for s in scores if s is not None]
        return sum(scores) / len(scores) if scores else None
    
    # Table 1: By Context grouped by resource
    rows_context = []
    for result in all_results:
        row = {
            'Model': result['model'],
            'Sentence - High Resource': avg_scores(result, high, 'sentence'),
            'Sentence - Medium Resource': avg_scores(result, medium, 'sentence'),
            'Sentence - Low Resource': avg_scores(result, low, 'sentence'),
            'Conversation - High Resource': avg_scores(result, high, 'dialogue'),
            'Conversation - Medium Resource': avg_scores(result, medium, 'dialogue'),
            'Conversation - Low Resource': avg_scores(result, low, 'dialogue'),
        }
        rows_context.append(row)
    
    df_context = pd.DataFrame(rows_context)
    df_context.to_csv(os.path.join(output_dir, 'default_resource_by_context.csv'), index=False)
    
    # Table 2: By Type grouped by resource
    rows_type = []
    for result in all_results:
        row = {
            'Model': result['model'],
            'Figurative - High Resource': avg_scores(result, high, 'figurative'),
            'Figurative - Medium Resource': avg_scores(result, medium, 'figurative'),
            'Figurative - Low Resource': avg_scores(result, low, 'figurative'),
            'Literal - High Resource': avg_scores(result, high_with_literal, 'literal'),
            'Literal - Medium Resource': avg_scores(result, medium_with_literal, 'literal'),
            'Literal - Low Resource': avg_scores(result, low_with_literal, 'literal'),
        }
        rows_type.append(row)
    
    df_type = pd.DataFrame(rows_type)
    df_type.to_csv(os.path.join(output_dir, 'default_resource_by_type.csv'), index=False)
    
    print(f"  Created: default_resource_by_context.csv")
    print(f"  Created: default_resource_by_type.csv")


# =============================================================================
# Reasoning Config Extraction
# =============================================================================

def extract_reasoning_results(data, model_name):
    """Extract results for reasoning config (sentence/dialogue only, figurative split)."""
    
    grouped = defaultdict(list)
    
    for entry in data:
        lang = normalize_language(entry['language'])
        context = entry.get('context_field', '')
        
        grouped[(lang, 'all')].append(entry)
        if context:
            grouped[(lang, context)].append(entry)
    
    result = {
        'model': model_name,
        'overall': calculate_accuracy(data),
    }
    
    for lang in LANGUAGES:
        result[f'{lang}_overall'] = calculate_accuracy(grouped.get((lang, 'all'), []))
        result[f'{lang}_sentence'] = calculate_accuracy(grouped.get((lang, 'sentence'), []))
        result[f'{lang}_dialogue'] = calculate_accuracy(grouped.get((lang, 'dialogue'), []))
    
    return result


def create_reasoning_csvs(all_results, output_dir):
    """Create CSVs for reasoning config."""
    
    # By language
    rows = []
    for result in all_results:
        row = {'Model': result['model'], 'Overall': result.get('overall')}
        for lang in LANGUAGES:
            display_name = LANGUAGE_DISPLAY_NAMES[lang]
            row[display_name] = result.get(f'{lang}_overall')
        rows.append(row)
    
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(output_dir, 'reasoning_by_language.csv'), index=False)
    
    # By context per language
    rows_context = []
    for result in all_results:
        row = {'Model': result['model']}
        for lang in LANGUAGES:
            display_name = LANGUAGE_DISPLAY_NAMES[lang]
            row[f'{display_name} - Sentence'] = result.get(f'{lang}_sentence')
            row[f'{display_name} - Dialogue'] = result.get(f'{lang}_dialogue')
        rows_context.append(row)
    
    df_context = pd.DataFrame(rows_context)
    df_context.to_csv(os.path.join(output_dir, 'reasoning_by_context.csv'), index=False)
    
    # By resource rating
    high = [l for l, r in RESOURCE_RATINGS.items() if r == 'High']
    medium = [l for l, r in RESOURCE_RATINGS.items() if r == 'Medium']
    low = [l for l, r in RESOURCE_RATINGS.items() if r == 'Low']
    
    def avg_scores(result, langs, suffix=None):
        if suffix:
            scores = [result.get(f'{l}_{suffix}') for l in langs]
        else:
            scores = [result.get(f'{l}_overall') for l in langs]
        scores = [s for s in scores if s is not None]
        return sum(scores) / len(scores) if scores else None
    
    rows_resource = []
    for result in all_results:
        row = {
            'Model': result['model'],
            'Overall - High Resource': avg_scores(result, high),
            'Overall - Medium Resource': avg_scores(result, medium),
            'Overall - Low Resource': avg_scores(result, low),
            'Sentence - High Resource': avg_scores(result, high, 'sentence'),
            'Sentence - Medium Resource': avg_scores(result, medium, 'sentence'),
            'Sentence - Low Resource': avg_scores(result, low, 'sentence'),
            'Conversation - High Resource': avg_scores(result, high, 'dialogue'),
            'Conversation - Medium Resource': avg_scores(result, medium, 'dialogue'),
            'Conversation - Low Resource': avg_scores(result, low, 'dialogue'),
        }
        rows_resource.append(row)
    
    df_resource = pd.DataFrame(rows_resource)
    df_resource.to_csv(os.path.join(output_dir, 'reasoning_by_resource.csv'), index=False)
    
    print(f"  Created: reasoning_by_language.csv")
    print(f"  Created: reasoning_by_context.csv")
    print(f"  Created: reasoning_by_resource.csv")


# =============================================================================
# Memorization Config Extraction
# =============================================================================

def extract_memorization_results(data, model_name):
    """Extract results for memorization config (single score per language)."""
    
    grouped = defaultdict(list)
    
    for entry in data:
        lang = normalize_language(entry['language'])
        grouped[lang].append(entry)
    
    result = {
        'model': model_name,
        'overall': calculate_accuracy(data),
    }
    
    for lang in LANGUAGES:
        result[f'{lang}_overall'] = calculate_accuracy(grouped.get(lang, []))
    
    return result


def create_memorization_csvs(all_results, output_dir):
    """Create CSVs for memorization config."""
    
    # By language
    rows = []
    for result in all_results:
        row = {'Model': result['model'], 'Overall': result.get('overall')}
        for lang in LANGUAGES:
            display_name = LANGUAGE_DISPLAY_NAMES[lang]
            row[display_name] = result.get(f'{lang}_overall')
        rows.append(row)
    
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(output_dir, 'memorization_by_language.csv'), index=False)
    
    # By resource rating
    high = [l for l, r in RESOURCE_RATINGS.items() if r == 'High']
    medium = [l for l, r in RESOURCE_RATINGS.items() if r == 'Medium']
    low = [l for l, r in RESOURCE_RATINGS.items() if r == 'Low']
    
    def avg_scores(result, langs):
        scores = [result.get(f'{l}_overall') for l in langs]
        scores = [s for s in scores if s is not None]
        return sum(scores) / len(scores) if scores else None
    
    rows_resource = []
    for result in all_results:
        row = {
            'Model': result['model'],
            'Overall': result.get('overall'),
            'High Resource': avg_scores(result, high),
            'Medium Resource': avg_scores(result, medium),
            'Low Resource': avg_scores(result, low),
        }
        rows_resource.append(row)
    
    df_resource = pd.DataFrame(rows_resource)
    df_resource.to_csv(os.path.join(output_dir, 'memorization_by_resource.csv'), index=False)
    
    print(f"  Created: memorization_by_language.csv")
    print(f"  Created: memorization_by_resource.csv")


# =============================================================================
# Bias Config Extraction
# =============================================================================

def extract_bias_results(data, model_name):
    """Extract results for bias config (overall + per language).
    
    Note: Vietnam excluded (no ISO split - requires both figurative and literal).
    """
    
    grouped = defaultdict(list)
    
    for entry in data:
        lang = normalize_language(entry['language'])
        if lang in LANGUAGES_WITH_BIAS:
            grouped[lang].append(entry)
    
    # Filter data to only include languages with bias
    filtered_data = [e for e in data if normalize_language(e['language']) in LANGUAGES_WITH_BIAS]
    
    result = {
        'model': model_name,
        'overall': calculate_accuracy(filtered_data),
    }
    
    for lang in LANGUAGES_WITH_BIAS:
        result[f'{lang}_overall'] = calculate_accuracy(grouped.get(lang, []))
    
    return result


def create_bias_csvs(all_results, output_dir):
    """Create CSVs for bias config (overall + per language + by resource).
    
    Note: Vietnam excluded (no ISO split - requires both figurative and literal).
    """
    
    # Table 1: Overall + per language
    rows = []
    for result in all_results:
        row = {
            'Model': result['model'],
            'Overall': result.get('overall'),
        }
        for lang in LANGUAGES_WITH_BIAS:
            display_name = LANGUAGE_DISPLAY_NAMES[lang]
            row[display_name] = result.get(f'{lang}_overall')
        rows.append(row)
    
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(output_dir, 'bias_overall.csv'), index=False)
    
    # Table 2: By resource rating (excluding Vietnam from medium)
    high = [l for l in LANGUAGES_WITH_BIAS if RESOURCE_RATINGS[l] == 'High']
    medium = [l for l in LANGUAGES_WITH_BIAS if RESOURCE_RATINGS[l] == 'Medium']
    low = [l for l in LANGUAGES_WITH_BIAS if RESOURCE_RATINGS[l] == 'Low']
    
    def avg_scores(result, langs):
        scores = [result.get(f'{l}_overall') for l in langs]
        scores = [s for s in scores if s is not None]
        return sum(scores) / len(scores) if scores else None
    
    rows_resource = []
    for result in all_results:
        row = {
            'Model': result['model'],
            'Overall': result.get('overall'),
            'High Resource': avg_scores(result, high),
            'Medium Resource': avg_scores(result, medium),
            'Low Resource': avg_scores(result, low),
        }
        rows_resource.append(row)
    
    df_resource = pd.DataFrame(rows_resource)
    df_resource.to_csv(os.path.join(output_dir, 'bias_by_resource.csv'), index=False)
    
    print(f"  Created: bias_overall.csv")
    print(f"  Created: bias_by_resource.csv")


# =============================================================================
# Main Processing
# =============================================================================

def find_results_files(results_dir, config_name):
    """Find all JSON files for a given config.
    
    Expected naming: {model}_{config}.json
    """
    pattern = os.path.join(results_dir, f"*_{config_name}.json")
    return glob.glob(pattern)


def process_config(results_dir, config_name, output_dir):
    """Process all models for a given config."""
    
    print(f"\n{'='*50}")
    print(f"Processing config: {config_name}")
    print(f"{'='*50}")
    
    # Find all result files for this config
    result_files = find_results_files(results_dir, config_name)
    
    if not result_files:
        print(f"  No result files found for {config_name} in {results_dir}")
        print(f"  Expected pattern: *_{config_name}.json")
        return
    
    all_results = []
    
    for result_file in sorted(result_files):
        model_name = get_model_name_from_file(result_file)
        print(f"  Found: {model_name}")
        
        data = load_json_results(result_file)
        
        # Extract based on config type
        if config_name == 'default':
            result = extract_default_results(data, model_name)
        elif config_name == 'reasoning':
            result = extract_reasoning_results(data, model_name)
        elif config_name == 'memorization':
            result = extract_memorization_results(data, model_name)
        elif config_name == 'bias':
            result = extract_bias_results(data, model_name)
        else:
            print(f"  Unknown config: {config_name}")
            continue
        
        all_results.append(result)
    
    if not all_results:
        print(f"  No results extracted for {config_name}")
        return
    
    # Create output directory
    config_output_dir = os.path.join(output_dir, config_name)
    os.makedirs(config_output_dir, exist_ok=True)
    
    # Generate CSVs
    print(f"\n  Generating CSVs...")
    if config_name == 'default':
        create_default_language_csv(all_results, config_output_dir)
        create_default_resource_csv(all_results, config_output_dir)
    elif config_name == 'reasoning':
        create_reasoning_csvs(all_results, config_output_dir)
    elif config_name == 'memorization':
        create_memorization_csvs(all_results, config_output_dir)
    elif config_name == 'bias':
        create_bias_csvs(all_results, config_output_dir)


def create_summary_csv(results_dir, output_dir, configs):
    """Create a summary CSV with overall scores across all configs."""
    
    print(f"\n{'='*50}")
    print("Creating summary CSV")
    print(f"{'='*50}")
    
    model_scores = defaultdict(dict)
    
    for config_name in configs:
        result_files = find_results_files(results_dir, config_name)
        
        for result_file in result_files:
            model_name = get_model_name_from_file(result_file)
            data = load_json_results(result_file)
            
            # Calculate overall accuracy
            if config_name == 'bias':
                # Filter to only languages with bias
                filtered_data = [e for e in data if normalize_language(e['language']) in LANGUAGES_WITH_BIAS]
                score = calculate_accuracy(filtered_data)
            else:
                score = calculate_accuracy(data)
            
            model_scores[model_name][config_name] = score
    
    # Create DataFrame
    rows = []
    for model_name, scores in sorted(model_scores.items()):
        row = {'Model': model_name}
        for config_name in configs:
            row[config_name.capitalize()] = scores.get(config_name)
        rows.append(row)
    
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(output_dir, 'summary.csv'), index=False)
    print(f"  Created: summary.csv")


def parse_args():
    parser = argparse.ArgumentParser(description="Extract MultIdiom results from closed-source model JSONs")
    parser.add_argument(
        "--results_dir",
        default="results/closed",
        help="Path to directory containing JSON result files"
    )
    parser.add_argument(
        "--output_dir",
        default="csv_results_closed",
        help="Output directory for CSV files"
    )
    parser.add_argument(
        "--config",
        nargs="+",
        default=['default', 'reasoning', 'memorization', 'bias'],
        choices=['default', 'reasoning', 'memorization', 'bias'],
        help="Which configs to process"
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    
    print("MultIdiom Results Extractor (Closed Source Models)")
    print(f"Results directory: {args.results_dir}")
    print(f"Output directory: {args.output_dir}")
    print(f"Configs: {args.config}")
    
    os.makedirs(args.output_dir, exist_ok=True)
    
    for config_name in args.config:
        process_config(args.results_dir, config_name, args.output_dir)
    
    # Create summary
    create_summary_csv(args.results_dir, args.output_dir, args.config)
    
    print(f"\n{'='*50}")
    print("Done!")
    print(f"{'='*50}")
    print(f"\nCSV files saved to: {args.output_dir}/")
    print("""
Expected input file naming:
  {model}_default.json
  {model}_reasoning.json
  {model}_memorization.json
  {model}_bias.json

Example:
  gpt-5.2-2025-12-11_default.json
  gemini-2.5_default.json
""")
