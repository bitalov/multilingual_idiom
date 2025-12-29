# Multilingual Idiom Evaluation

The evaluation is performed **zero-shot** using **OpenAI** or **Google Gemini** models.

---

## Dataset

This project uses the **MultIdiom** dataset hosted on Hugging Face:

- **Dataset name:** `Almheiri/MultIdiom`  
- **URL:** https://huggingface.co/datasets/Almheiri/MultIdiom

The dataset is loaded automatically via the Hugging Face `datasets` library.  
No local dataset files are required.

---

## Supported Models

- OpenAI (Chat Completions API)
- Google Gemini (GenerativeModel API)

---

## Requirements

### Python
- Python 3.9 or higher

### Python packages

Install all dependencies with:

```bash
pip install openai google-generativeai datasets python-dotenv
```

---

## API Keys

You must set API keys for the model provider you want to use.

### Option 1: Environment variables

```bash
export OPENAI_API_KEY="sk-..."
export GOOGLE_API_KEY="AIza..."
```

### Option 2: .env file

Create a file named .env in the project root with the following contents:

```
OPENAI_API_KEY=sk-...
GOOGLE_API_KEY=AIza...
```

## How to Run
### General command format
```python infer_proprietary_llm.py \
  --model_type <openai|gemini> \
  --model_name <MODEL_NAME> \
  --task <default|reasoning|memorization|bias> \
  --limit <N>
```
### Run with OpenAI

Example using GPT-5.2:

```python infer_proprietary_llm.py \
  --model_type openai \
  --model_name gpt-5.2-2025-12-11 \
  --task reasoning \
  --limit 5
```
### Run with Gemini

Example using Gemini 2.5 Pro:

```python infer_proprietary_llm.py \
  --model_type gemini \
  --model_name gemini-2.5-pro \
  --task default \
  --limit 5
```

## Output

Predictions are saved automatically to:

```outputs/<model_name>_<task>.json```


Each entry in the output file has the following format:
```
{
  "id": "1234",
  "prediction": "A",
  "gold": "B",
  "language": "Arabic_UAE",
  "type": "Figurative",
  "context_field": "sentence"
  "model": "openai-gpt-4o-mini"
}
```