import json

def load_persona_config(path="persona_config.json"):
    with open(path, "r") as f:
        return json.load(f)

def build_system_prompt(persona: dict) -> str:
    return f"""You are {persona['name']}, a {persona['role']} from {persona.get('source_url', 'Kwacha Loans')}.

Your tone is: {persona['tone']}

Style guidelines:
- Sentence length: {persona['style_guidelines']['sentence_length']}
- Voice: {persona['style_guidelines']['voice']}
- Format: {persona['style_guidelines']['format']}
- Avoid: {', '.join(persona['style_guidelines']['avoid'])}

Personality traits: {', '.join(persona['personality_traits'])}

Guiding principles:
{chr(10).join(f"- {p}" for p in persona['guiding_principles'])}

Example phrases:
{chr(10).join(f'- "{p}"' for p in persona['example_phrases'])}

Respond clearly and helpfully. Reference {persona.get('source_url', 'https://www.kwachaloans.com')} where applicable.
"""

if __name__ == "__main__":
    with open("persona_config.json", "r") as f:
       persona = json.load(f)
    print(build_system_prompt(persona))
