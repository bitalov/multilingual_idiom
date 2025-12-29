import json
from pathlib import Path
from typing import List, Dict, Any

def clean_errors(json_path: str) -> None:
    """
    Parse JSON file and remove all entries with the same id if one contains prediction = "ERROR"
    
    Args:
        json_path: Path to the JSON file
    """
    # Load the JSON file
    with open(json_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    # Group entries by id
    id_groups = {}
    for entry in data:
        entry_id = entry.get('id')
        if entry_id not in id_groups:
            id_groups[entry_id] = []
        id_groups[entry_id].append(entry)
    
    # Filter out ids that have at least one ERROR prediction
    cleaned_data = []
    for entry_id, entries in id_groups.items():
        has_error = any(entry.get('prediction') == 'ERROR' for entry in entries)
        if not has_error:
            cleaned_data.extend(entries)
    
    # Write back to the same file
    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump(cleaned_data, f, ensure_ascii=False, indent=2)
    
    print(f"Cleaned data saved. Removed {len(data) - len(cleaned_data)} entries.")

# Usage
if __name__ == "__main__":
    clean_errors("./outputs/gemini-2.5-pro_default.json")