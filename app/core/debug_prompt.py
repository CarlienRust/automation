import os
import json
from core.steve import build_system_prompt
from transformers import AutoTokenizer

# Load persona config
def load_persona_config():
    base_dir = os.path.dirname(os.path.abspath(__file__))  # absolute path to core/
    path = os.path.join(base_dir, "persona_config.json")
    with open(path, "r") as f:
        return json.load(f)

# Tokenizer init (adjust model if needed)
tokenizer = AutoTokenizer.from_pretrained("sentence-transformers/all-MiniLM-L6-v2")

def tokenize(text):
    return tokenizer(text, truncation=False, add_special_tokens=False)

def count_tokens(text):
    return len(tokenize(text)["input_ids"])

def truncate_text(text, max_tokens):
    tokens = tokenize(text)["input_ids"]
    if len(tokens) <= max_tokens:
        return text
    truncated_tokens = tokens[:max_tokens]
    return tokenizer.decode(truncated_tokens, clean_up_tokenization_spaces=True)

def debug_print_prompt(persona_config, context, history, query, client_metadata, max_total_tokens=512):
    system_prompt_base = build_system_prompt(persona_config)
    system_prompt = (
        system_prompt_base
        + f"\nUse client metadata (client_id: {client_metadata.get('client_id')}, "
        f"location: {client_metadata.get('location')}, persona: {client_metadata.get('persona')}) "
        "to recommend tailored response with specific terms."
    )

    user_prompt_parts = []
    if context:
        user_prompt_parts.append(f"Context:\n{context}")
    if history:
        user_prompt_parts.append(f"Conversation history:\n{history}")
    user_prompt_parts.append(f"Question:\n{query}")
    user_prompt = "\n\n".join(user_prompt_parts)

    # Count tokens
    system_tokens = count_tokens(system_prompt)
    user_tokens = count_tokens(user_prompt)
    total_tokens = system_tokens + user_tokens

    print("\n===== 🧠 SYSTEM PROMPT =====")
    print(system_prompt)
    print(f"\nTokens: {system_tokens}")

    print("\n===== 🗣️ USER PROMPT =====")
    print(user_prompt)
    print(f"\nTokens: {user_tokens}")

    print(f"\n===== 🔢 TOTAL TOKENS: {total_tokens} =====")

    # Auto truncate user prompt if needed
    if total_tokens > max_total_tokens:
        # Heuristic: truncate user prompt more aggressively
        allowed_user_tokens = max_total_tokens - system_tokens
        truncated_user_prompt = truncate_text(user_prompt, allowed_user_tokens)
        truncated_user_tokens = count_tokens(truncated_user_prompt)
        print("\n===== ⚠️ USER PROMPT TRUNCATED =====")
        print(truncated_user_prompt)
        print(f"\nTokens after truncation: {truncated_user_tokens}")
        print(f"Total tokens now approx: {system_tokens + truncated_user_tokens}")

        return system_prompt, truncated_user_prompt

    return system_prompt, user_prompt

if __name__ == "__main__":
    # Quick local test
    persona = load_persona_config()
    example_context = "Loan rates are currently 8.5%."
    example_history = "User: What is my repayment schedule?\nAssistant: Your schedule depends on the loan amount."
    example_query = "Can I apply for a mortgage loan?"
    example_metadata = {
        "client_id": "test123",
        "location": "CPT",
        "persona": "New"
    }

    debug_print_prompt(persona, example_context, example_history, example_query, example_metadata)
