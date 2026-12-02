"""Test set: 10 schemas × 20 prompts = 200 chat requests, identical for both decoding arms.

Every row carries the schema text in its system message, so the unconstrained baseline is told the same
thing the constrained arm is. Each prompt is drawn from (template × subject) without replacement, by a
`random.Random` seeded from (seed, schema index) so adding a schema never reshuffles the others.
No tokenizer here: the chat template is applied by the decoding script on the GPU runtime.
"""

from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path

from gcd.models import MODELS, schema_for

TESTSET_VERSION = 2  # 2: schemas with maxItems and unrolled depth caps (DECISIONS 47)
DEFAULT_SEED = 0
PROMPTS_PER_SCHEMA = 20
DEFAULT_PATH = Path(__file__).resolve().parents[2] / "data" / "testset.jsonl"

SYSTEM_TEMPLATE = (
    "You are a JSON generator. Reply with a single JSON object that conforms to the JSON Schema below. "
    "Write compact JSON with no spaces or line breaks, include every property in the order the schema "
    "lists it, and use null for optional values you leave empty. Output only the JSON object: no code "
    "fences, no explanations.\n\nJSON Schema:\n{schema}"
)

# Per schema: (templates, subjects). Each template has one "{}" for the subject.
PROMPTS: dict[str, tuple[list[str], list[str]]] = {
    "person": (
        ["Create a profile for a fictional {}.", "Describe a made-up {} as a person record."],
        ["nurse from Lagos", "retired pilot", "college student in Seoul", "chess coach", "farmer in Iowa",
         "software engineer in Berlin", "street musician", "marine biologist", "librarian in Lyon",
         "teenage skateboarder", "museum curator", "bakery owner"],
    ),
    "product": (
        ["Create a catalog entry for {}.", "Write the product record for {} sold in an online shop."],
        ["a stainless steel water bottle", "noise-cancelling headphones", "a cast iron skillet",
         "a children's picture book", "a yoga mat", "a mechanical keyboard", "organic green tea",
         "a camping tent for two", "a leather wallet", "a USB-C charger", "running shoes", "a desk lamp"],
    ),
    "customer": (
        ["Create a customer record for {}.", "Register {} as a new customer."],
        ["a bookshop owner in Dublin", "a student who ships to her parents' house", "a dentist in Austin",
         "a small bakery in Naples", "a retired teacher in Toronto", "a freelance designer in Lisbon",
         "a hotel in Kyoto", "a graduate student in Melbourne", "a plumber in Manchester",
         "a startup office in Nairobi", "a family in São Paulo", "a gym in Chicago"],
    ),
    "order": (
        ["Create an order record for {}.", "Write the order for a customer who bought {}."],
        ["two books and a bookmark", "a laptop and a mouse", "three bags of coffee beans",
         "a birthday cake and candles", "garden tools", "a winter coat that was later cancelled",
         "school supplies for two kids", "a phone case shipped yesterday", "pet food and a leash",
         "paint and brushes", "a delivered set of kitchen knives", "board games for a party"],
    ),
    "tool_call": (
        ["Choose a tool call for this user request: {}",
         "An agent receives the request \"{}\". Emit its tool call."],
        ["What is 17% of 2,340?", "Find recent news about fusion energy.", "Will it rain in Paris tomorrow?",
         "Email my landlord that the heater is broken.", "Look up the population of Peru.",
         "What is the square root of 7921?", "Is it windy in Chicago right now?",
         "Search for vegan lasagna recipes.", "Tell Sam the meeting moved to 3pm.",
         "Convert 98.6 Fahrenheit to Celsius.", "Find papers on speculative decoding.",
         "How cold is it in Oslo today?"],
    ),
    "recipe": (
        ["Write a recipe record for {}.", "Give the structured recipe for {}."],
        ["pancakes", "chicken curry", "guacamole", "tomato soup", "banana bread", "vegetable stir-fry",
         "lemonade", "beef chili", "mushroom risotto", "chocolate chip cookies", "greek salad",
         "shakshuka"],
    ),
    "weather": (
        ["Report the current weather for {}.", "Write a weather report for {} on a typical day."],
        ["Reykjavik in winter", "Dubai in summer", "London in autumn", "Mumbai during the monsoon",
         "Denver during a snowstorm", "San Francisco on a foggy morning", "Sydney in spring",
         "Toronto on a calm day", "Cairo at noon", "Seattle in November", "Singapore after a storm",
         "Madrid in July"],
    ),
    "movie_review": (
        ["Write a review record for {}.", "Review {} as a structured record."],
        ["a 1990s action movie", "a recent animated film about robots", "a slow-burn horror film",
         "a documentary about bees", "a romantic comedy set in Paris", "a space opera sequel",
         "a courtroom drama", "a silent-era comedy", "a coming-of-age drama", "a zombie comedy",
         "a nature documentary about oceans", "a superhero origin story"],
    ),
    "org_chart": (
        ["Describe the org chart of {} with at most two levels below the top.",
         "Write the reporting tree for {}, keeping it small."],
        ["a five-person startup", "a hospital ward", "a school's science department", "a restaurant kitchen",
         "a small newspaper", "a research lab", "a regional sales team", "a film crew", "a support team",
         "a family-run hotel", "a university robotics club", "a construction crew"],
    ),
    "comment_thread": (
        ["Write a short comment thread (at most three comments deep) about {}.",
         "Create a comment and its replies discussing {}, no more than three levels."],
        ["a new phone release", "a local election", "a recipe that failed", "a rainy marathon",
         "a bug in an open-source library", "a museum's new exhibit", "a controversial referee call",
         "a cat that learned to open doors", "remote work", "a delayed train", "a solar eclipse",
         "a bookstore closing"],
    ),
}


def system_prompt(schema_name: str) -> str:
    schema = json.dumps(schema_for(schema_name), separators=(",", ":"))
    return SYSTEM_TEMPLATE.format(schema=schema)


def build_testset(seed: int = DEFAULT_SEED, per_schema: int = PROMPTS_PER_SCHEMA) -> list[dict]:
    """Return the test-set rows, in schema order then prompt order."""
    rows = []
    for si, name in enumerate(MODELS):
        templates, subjects = PROMPTS[name]
        combos = [(t, s) for t in templates for s in subjects]
        if per_schema > len(combos):
            raise ValueError(f"{name}: only {len(combos)} prompt combinations for {per_schema} prompts")
        rng = random.Random(f"{seed}:{si}")
        system = system_prompt(name)
        for i, (tmpl, subject) in enumerate(rng.sample(combos, per_schema)):
            rows.append(
                {
                    "id": f"{name}-{i:02d}",
                    "schema_name": name,
                    "messages": [
                        {"role": "system", "content": system},
                        {"role": "user", "content": tmpl.format(subject)},
                    ],
                    "testset_version": TESTSET_VERSION,
                    "seed": seed,
                }
            )
    return rows


def dumps(rows: list[dict]) -> str:
    """Serialize rows to JSONL text (one compact object per line)."""
    return "".join(json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n" for r in rows)


def load_testset(path: str | Path = DEFAULT_PATH) -> list[dict]:
    with Path(path).open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def file_sha256(path: str | Path = DEFAULT_PATH) -> str:
    """Hash of the test-set file, recorded in every result's config."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()
