"""
MultIdiom Results Extractor

Extracts results from lm-eval JSON files and generates CSV reports.

Usage:
    python extract_results.py --results_dir results/MultIdiom --output_dir csv_results
    python extract_results.py --results_dir results/MultIdiom --config default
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

def find_results_file(model_dir):
    """Find the most recent results JSON file in a model directory."""
    pattern = os.path.join(model_dir, "**", "results_*.json")
    files = glob.glob(pattern, recursive=True)
    if not files:
        return None
    # Return most recent file
    return max(files, key=os.path.getmtime)


def load_results(filepath):
    """Load results from JSON file."""
    with open(filepath, 'r', encoding='utf-8') as f:
        data = json.load(f)
    return data.get('results', {})


def get_acc(results, key):
    """Extract accuracy from results dict."""
    if key in results:
        return results[key].get('acc,none', None)
    return None


def get_model_name(model_dir):
    """Extract clean model name from directory path."""
    return os.path.basename(model_dir)


def format_acc(value):
    """Format accuracy as percentage string."""
    if value is None:
        return ""
    return f"{value * 100:.2f}"


# =============================================================================
# Default Config Extraction
# =============================================================================

def extract_default_results(results, model_name):
    """Extract results for default config (figurative/literal × sentence/dialogue).
    
    Note: Vietnam only has figurative split (no literal).
    """
    
    data = {
        'model': model_name,
        'overall': get_acc(results, 'MultIdiom'),
    }
    
    # Per-language results
    for lang in LANGUAGES:
        prefix = f"MultIdiom_{lang}"
        
        # Overall language score
        data[f'{lang}_overall'] = get_acc(results, prefix)
        
        # Figurative scores (all languages have this)
        data[f'{lang}_figurative'] = get_acc(results, f"{prefix}_figurative")
        data[f'{lang}_figurative_sentence'] = get_acc(results, f"{prefix}_figurative_sentence")
        data[f'{lang}_figurative_dialogue'] = get_acc(results, f"{prefix}_figurative_dialogue")
        
        # Literal scores (Vietnam doesn't have these)
        if lang not in FIGURATIVE_ONLY_LANGUAGES:
            data[f'{lang}_literal'] = get_acc(results, f"{prefix}_literal")
            data[f'{lang}_literal_sentence'] = get_acc(results, f"{prefix}_literal_sentence")
            data[f'{lang}_literal_dialogue'] = get_acc(results, f"{prefix}_literal_dialogue")
        else:
            data[f'{lang}_literal'] = None
            data[f'{lang}_literal_sentence'] = None
            data[f'{lang}_literal_dialogue'] = None
        
        # Aggregated context scores
        fig_sent = data[f'{lang}_figurative_sentence']
        fig_dial = data[f'{lang}_figurative_dialogue']
        lit_sent = data[f'{lang}_literal_sentence']
        lit_dial = data[f'{lang}_literal_dialogue']
        
        # Sentence overall (average of figurative_sentence and literal_sentence if both exist)
        if lang in FIGURATIVE_ONLY_LANGUAGES:
            # Vietnam: only figurative
            data[f'{lang}_sentence'] = fig_sent
            data[f'{lang}_dialogue'] = fig_dial
        else:
            # Other languages: average of figurative and literal
            if fig_sent is not None and lit_sent is not None:
                data[f'{lang}_sentence'] = (fig_sent + lit_sent) / 2
            else:
                data[f'{lang}_sentence'] = fig_sent or lit_sent
                
            if fig_dial is not None and lit_dial is not None:
                data[f'{lang}_dialogue'] = (fig_dial + lit_dial) / 2
            else:
                data[f'{lang}_dialogue'] = fig_dial or lit_dial
    
    return data


def create_default_language_csv(all_results, output_dir):
    """Create CSV with per-language breakdown for default config.
    
    Note: Vietnam only has figurative split (no literal).
    """
    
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
    # Note: Vietnam only has figurative, literal column will be empty for Vietnam
    rows_type = []
    for result in all_results:
        row = {'Model': result['model']}
        for lang in LANGUAGES:
            display_name = LANGUAGE_DISPLAY_NAMES[lang]
            row[f'{display_name} - Figurative'] = result.get(f'{lang}_figurative')
            if lang not in FIGURATIVE_ONLY_LANGUAGES:
                row[f'{display_name} - Literal'] = result.get(f'{lang}_literal')
            # Skip literal column for figurative-only languages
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
    """Create CSV grouped by resource rating for default config (matching screenshot format).
    
    Note: Vietnam only has figurative, so it's excluded from literal averages.
    """
    
    # Group languages by resource rating
    high = [l for l, r in RESOURCE_RATINGS.items() if r == 'High']
    medium = [l for l, r in RESOURCE_RATINGS.items() if r == 'Medium']
    low = [l for l, r in RESOURCE_RATINGS.items() if r == 'Low']
    
    # For literal scores, exclude figurative-only languages
    high_with_literal = [l for l in high if l not in FIGURATIVE_ONLY_LANGUAGES]
    medium_with_literal = [l for l in medium if l not in FIGURATIVE_ONLY_LANGUAGES]
    low_with_literal = [l for l in low if l not in FIGURATIVE_ONLY_LANGUAGES]
    
    def avg_scores(result, langs, suffix):
        """Calculate average score across languages for a given metric suffix."""
        scores = [result.get(f'{l}_{suffix}') for l in langs]
        scores = [s for s in scores if s is not None]
        return sum(scores) / len(scores) if scores else None
    
    # Table 1: By Context grouped by resource (matching screenshot format)
    # Columns: Model | Sentence (High, Medium, Low) | Conversation (High, Medium, Low)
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
    
    # Table 2: By Type grouped by resource (matching screenshot format)
    # Columns: Model | Figurative (High, Medium, Low) | Literal (High, Medium, Low)
    # Note: For literal, exclude Vietnam (figurative-only)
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

def extract_reasoning_results(results, model_name):
    """Extract results for reasoning config (sentence/dialogue only, figurative split)."""
    
    data = {
        'model': model_name,
        'overall': get_acc(results, 'MultIdiom_reasoning'),
    }
    
    for lang in LANGUAGES:
        prefix = f"MultIdiom_reasoning_{lang}"
        
        data[f'{lang}_overall'] = get_acc(results, prefix)
        data[f'{lang}_sentence'] = get_acc(results, f"{prefix}_sentence")
        data[f'{lang}_dialogue'] = get_acc(results, f"{prefix}_dialogue")
    
    return data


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

def extract_memorization_results(results, model_name):
    """Extract results for memorization config (single score per language)."""
    
    data = {
        'model': model_name,
        'overall': get_acc(results, 'MultIdiom_memorization'),
    }
    
    for lang in LANGUAGES:
        key = f"MultIdiom_memorization_{lang}"
        data[f'{lang}_overall'] = get_acc(results, key)
    
    return data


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

def extract_bias_results(results, model_name):
    """Extract results for bias config (overall + per language).
    
    Note: Vietnam excluded (no ISO split - requires both figurative and literal).
    """
    
    data = {
        'model': model_name,
        'overall': get_acc(results, 'MultIdiom_bias'),
    }
    
    # Per-language scores (excluding Vietnam which has no bias eval)
    for lang in LANGUAGES_WITH_BIAS:
        key = f"MultIdiom_bias_{lang}"
        data[f'{lang}_overall'] = get_acc(results, key)
    
    return data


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
        # Add per-language scores (excluding Vietnam)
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

def process_config(results_dir, config_name, output_dir):
    """Process all models for a given config."""
    
    config_dir = os.path.join(results_dir, config_name)
    if not os.path.exists(config_dir):
        print(f"Warning: Config directory not found: {config_dir}")
        return
    
    print(f"\n{'='*50}")
    print(f"Processing config: {config_name}")
    print(f"{'='*50}")
    
    # Find all model directories
    model_dirs = [d for d in glob.glob(os.path.join(config_dir, "*")) if os.path.isdir(d)]
    
    if not model_dirs:
        print(f"  No model directories found in {config_dir}")
        return
    
    all_results = []
    
    for model_dir in sorted(model_dirs):
        model_name = get_model_name(model_dir)
        results_file = find_results_file(model_dir)
        
        if not results_file:
            print(f"  Warning: No results file found for {model_name}")
            continue
        
        print(f"  Found: {model_name}")
        results = load_results(results_file)
        
        # Extract based on config type
        if config_name == 'default':
            data = extract_default_results(results, model_name)
        elif config_name == 'reasoning':
            data = extract_reasoning_results(results, model_name)
        elif config_name == 'memorization':
            data = extract_memorization_results(results, model_name)
        elif config_name == 'bias':
            data = extract_bias_results(results, model_name)
        else:
            print(f"  Unknown config: {config_name}")
            continue
        
        all_results.append(data)
    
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
    
    # Collect all models and their overall scores
    model_scores = defaultdict(dict)
    
    for config_name in configs:
        config_dir = os.path.join(results_dir, config_name)
        if not os.path.exists(config_dir):
            continue
        
        model_dirs = [d for d in glob.glob(os.path.join(config_dir, "*")) if os.path.isdir(d)]
        
        for model_dir in model_dirs:
            model_name = get_model_name(model_dir)
            results_file = find_results_file(model_dir)
            
            if not results_file:
                continue
            
            results = load_results(results_file)
            
            # Get overall score for this config
            if config_name == 'default':
                key = 'MultIdiom'
            else:
                key = f'MultIdiom_{config_name}'
            
            score = get_acc(results, key)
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
    parser = argparse.ArgumentParser(description="Extract MultIdiom results to CSV")
    parser.add_argument(
        "--results_dir",
        default="results/MultIdiom",
        help="Path to results directory"
    )
    parser.add_argument(
        "--output_dir",
        default="csv_results",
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
    
    print("MultIdiom Results Extractor")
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
