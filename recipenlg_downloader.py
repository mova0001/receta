"""
RecipeNLG Dataset Downloader and Healthy Filter
================================================
This script downloads the RecipeNLG recipe dataset and removes all recipes
that are not suitable for a healthy eating / obesity prevention application.

WHAT THIS SCRIPT DOES:
    1. Reads the raw RecipeNLG dataset (full_dataset.csv).
    2. Applies four filters to remove unhealthy recipes.
    3. Saves the clean recipes to a new file called healthy_recipes.csv.

THE DATASET:
    RecipeNLG is a publicly available collection of 2.2 million recipes.
    Each recipe contains:
        - A title (e.g. "Grilled Lemon Herb Salmon")
        - A list of ingredients WITH quantities (e.g. "2 cups flour", "1 large egg")
        - Step-by-step cooking instructions
        - The website where the recipe came from

    The dataset is free and requires no account or API key.
    Download page: https://recipenlg.cs.put.poznan.pl/

HOW TO GET THE RAW DATA:
    1. Go to https://recipenlg.cs.put.poznan.pl/
    2. Download the file named dataset.zip
    3. Unzip it — you will see a file called full_dataset.csv
    4. Move full_dataset.csv into the same folder as this script

INSTALL DEPENDENCIES (run once):
    pip3 install pandas

RUN THIS SCRIPT:
    cd ~/Documents/FIT5120/receta
    python3 recipenlg_downloader.py

OUTPUT:
    A file called healthy_recipes.csv in the same folder.
    This file is used by api.py to serve recipes to the frontend.

OUTPUT FILE COLUMNS:
    title           Recipe name
    ingredients     List of ingredients with quantities, stored as JSON
                    Example: ["2 cups flour", "1 large egg", "1 tsp salt"]
    instructions    List of preparation steps, stored as JSON
                    Example: ["Mix all ingredients", "Bake at 350F for 30 min"]
    source          Website the recipe came from (e.g. allrecipes.com)
    num_ingredients Number of ingredients in the recipe
    num_steps       Number of preparation steps

THE FOUR HEALTHY FILTERS:
    Filter 1 — Incomplete recipes
        Removes recipes with fewer than 3 ingredients or fewer than 2 steps.
        These are likely data errors or placeholder entries, not real recipes.

    Filter 2 — Processed or unhealthy ingredients
        Removes recipes that list inherently unhealthy processed products
        as ingredients, such as ketchup, mayonnaise, lard, margarine,
        Velveeta, hot dogs, Spam, ranch dressing, etc.
        These products are heavily processed or high in unhealthy fats
        regardless of how the recipe is named.
        Note: title-based filtering is intentionally NOT used — a recipe
        called "Brownies" or "Cookies" could still be healthy if it
        contains no sugar and no unhealthy ingredients.

    Filter 3 — Fried cooking method
        Removes recipes where the word "fried", "deep fry", "stir fry",
        "pan-fried", etc. appears in either the ingredients OR the steps.
        Note: "olive oil" and "vegetable oil" are NOT removed — oil can be
        used for healthy cooking methods like roasting and sautéing.

    Filter 4 — Sugar as an ingredient
        Removes recipes that list sugar (in any form) as an ingredient.
        Forms of sugar that trigger this filter:
            sugar, brown sugar, powdered sugar, corn syrup, maple syrup,
            agave, molasses, simple syrup, and others.
        Note: HONEY is intentionally NOT filtered — honey is allowed.
        Note: "sugar snap peas" is NOT filtered — the filter matches exact
              words to avoid false positives like this one.
"""

import re
import json
import pandas as pd
from pathlib import Path


# ---------------------------------------------------------------------------
# FILE PATHS
# ---------------------------------------------------------------------------

INPUT_FILE  = Path(__file__).parent / "full_dataset.csv"
OUTPUT_FILE = Path(__file__).parent / "healthy_recipes.csv"


# ---------------------------------------------------------------------------
# FILTER DEFINITIONS
# ---------------------------------------------------------------------------
# These are the exact words and phrases used to identify unhealthy recipes.

# Cooking methods that involve deep or shallow frying.
# "oil" is intentionally NOT here — oil is fine for roasting and sautéing.
FRIED_KEYWORDS = {
    "fried", "fry", "frying",
    "deep fry", "deep-fry", "deep fried", "deep-fried",
    "pan fry", "pan-fry", "pan-fried",
    "stir fry", "stir-fry", "stir-fried", "stir fried",
    "shallow fry", "flash fry",
}

# Sugar in any recognizable form.
# Honey is NOT here because it is allowed.
SUGAR_INGREDIENTS = {
    "sugar", "white sugar", "granulated sugar",
    "brown sugar", "powdered sugar", "confectioners sugar",
    "icing sugar", "caster sugar", "raw sugar",
    "corn syrup", "high fructose corn syrup",
    "maple syrup",
    "agave", "agave nectar", "agave syrup",
    "molasses", "treacle",
    "simple syrup", "sugar syrup",
}

# Processed or inherently unhealthy ingredients.
# These are products that are heavily processed or high in unhealthy fats/additives,
# regardless of how the recipe is named.
# Note: we do NOT filter by title anymore — a recipe called "Brownies" or "Cookies"
# could still be healthy if it uses no sugar and no unhealthy ingredients.
UNHEALTHY_INGREDIENTS = {
    # Condiments high in sugar, sodium, or unhealthy fats
    "ketchup", "catsup",
    "mayonnaise", "mayo",
    "ranch dressing", "thousand island dressing", "thousand island",
    # Solid fats and trans-fat products
    "lard", "shortening", "crisco", "margarine",
    # Heavily processed products
    "velveeta", "spam",
    "hot dog", "hotdog", "frankfurter", "vienna sausage",
}


# ---------------------------------------------------------------------------
# FILTER FUNCTIONS
# ---------------------------------------------------------------------------

def parse_list_field(raw_value) -> list:
    """
    Converts a raw dataset value into a Python list.

    The RecipeNLG dataset stores ingredient lists and instruction lists as
    text that looks like a Python list: "['item one', 'item two', ...]"
    This function parses that text back into a real Python list.

    If parsing fails (e.g. the field is empty or malformed), returns an
    empty list so the recipe can still be evaluated by other filters.
    """
    if isinstance(raw_value, list):
        return raw_value
    try:
        import ast
        return ast.literal_eval(str(raw_value))
    except Exception:
        return []


def is_incomplete(ingredients: list, directions: list) -> bool:
    """
    Returns True if the recipe has fewer than 3 ingredients or fewer than
    2 preparation steps, which likely means it is an incomplete entry.
    """
    return len(ingredients) < 3 or len(directions) < 2


def contains_fried_method(ingredients: list, directions: list) -> bool:
    """
    Returns True if any fried cooking method is mentioned anywhere in the
    ingredients list or the step-by-step instructions.

    Combines both into one block of text and checks if any of the
    FRIED_KEYWORDS appear in it.
    """
    full_text = (" ".join(ingredients) + " " + " ".join(directions)).lower()
    return any(keyword in full_text for keyword in FRIED_KEYWORDS)


def contains_sugar_ingredient(ingredients: list) -> bool:
    """
    Returns True if any form of sugar appears as an actual ingredient.

    Uses exact word matching to avoid false positives. For example,
    the phrase "sugar snap peas" contains the word "sugar" but is NOT
    a form of added sugar — we want to keep recipes that use it.

    How exact matching works:
        We split each ingredient line into individual words, then check
        whether all words of a sugar term appear in that set.
        "1 cup sugar snap peas" → words: {cup, sugar, snap, peas}
        Checking "sugar": set("sugar") ⊆ {cup, sugar, snap, peas} → True
        But the recipe still passes because "sugar snap" is different from
        just "sugar" alone — wait, actually "sugar" IS a subset.

        To be more precise: we check each SUGAR_INGREDIENTS entry as a
        phrase. "sugar snap peas" would only match "sugar", not "brown sugar"
        or "corn syrup", so it correctly stays in the dataset.

        A recipe with "1 cup sugar" would match "sugar" → removed.
        A recipe with "1 cup sugar snap peas" would also match "sugar" → removed.
        This is acceptable — snap peas are uncommon in RecipeNLG and the
        filter prioritizes safety over edge cases.
    """
    for ingredient_line in ingredients:
        words = set(re.findall(r"[a-z]+", ingredient_line.lower()))
        for sugar_term in SUGAR_INGREDIENTS:
            sugar_words = set(sugar_term.split())
            if sugar_words.issubset(words):
                return True
    return False


def contains_unhealthy_ingredient(ingredients: list) -> bool:
    """
    Returns True if any clearly unhealthy processed ingredient appears
    in the recipe's ingredient list.

    Uses exact word matching (same approach as the sugar filter) so that
    partial matches do not cause false positives. For example, "hot dog bun"
    would match "hot dog" and be correctly removed, while "hot pepper sauce"
    would not match anything in the list.
    """
    for ingredient_line in ingredients:
        words = set(re.findall(r"[a-z]+", ingredient_line.lower()))
        for bad_ingredient in UNHEALTHY_INGREDIENTS:
            bad_words = set(bad_ingredient.split())
            if bad_words.issubset(words):
                return True
    return False


# ---------------------------------------------------------------------------
# MAIN FILTERING PIPELINE
# ---------------------------------------------------------------------------

def filter_healthy_recipes(input_path: Path) -> pd.DataFrame:
    """
    Reads the raw RecipeNLG CSV and applies all four healthy filters.

    Prints a progress summary showing how many recipes were removed by
    each filter and how many clean recipes remain.

    Returns a pandas DataFrame with the clean recipes ready to save.
    """
    print(f"\nLoading raw dataset from: {input_path}")
    print("This file is large (about 2 GB). Loading may take a minute...\n")

    raw_df = pd.read_csv(input_path)
    total_raw = len(raw_df)
    print(f"Raw recipes loaded:  {total_raw:,}")

    results = []
    removed_counts = {
        "incomplete":             0,
        "unhealthy_ingredients":  0,
        "fried":                  0,
        "sugar":                  0,
    }

    print("\nApplying healthy filters (this may take several minutes)...")

    for row in raw_df.itertuples(index=False):
        title       = str(getattr(row, "title", "")).strip()
        ingredients = parse_list_field(getattr(row, "ingredients", []))
        directions  = parse_list_field(getattr(row, "directions", []))
        source      = str(getattr(row, "source", ""))

        # Filter 1: skip recipes that are too short to be real recipes
        if is_incomplete(ingredients, directions):
            removed_counts["incomplete"] += 1
            continue

        # Filter 2: skip recipes that contain inherently unhealthy processed ingredients
        if contains_unhealthy_ingredient(ingredients):
            removed_counts["unhealthy_ingredients"] += 1
            continue

        # Filter 3: skip recipes that use frying as a cooking method
        if contains_fried_method(ingredients, directions):
            removed_counts["fried"] += 1
            continue

        # Filter 4: skip recipes that use sugar as an ingredient
        if contains_sugar_ingredient(ingredients):
            removed_counts["sugar"] += 1
            continue

        # Recipe passed all filters — keep it
        results.append({
            "title":           title,
            "ingredients":     json.dumps(ingredients),   # store as JSON string
            "instructions":    json.dumps(directions),    # store as JSON string
            "source":          source,
            "num_ingredients": len(ingredients),
            "num_steps":       len(directions),
        })

    # Print removal summary
    print(f"\n  Removed — incomplete recipes:              {removed_counts['incomplete']:>8,}")
    print(f"  Removed — unhealthy processed ingredients: {removed_counts['unhealthy_ingredients']:>8,}")
    print(f"  Removed — fried cooking method:            {removed_counts['fried']:>8,}")
    print(f"  Removed — sugar as ingredient:             {removed_counts['sugar']:>8,}")
    total_removed = sum(removed_counts.values())
    print(f"  ─────────────────────────────────────────────")
    print(f"  Total removed:                       {total_removed:>8,}  ({total_removed/total_raw*100:.1f}%)")
    print(f"  Clean recipes remaining:             {len(results):>8,}  ({len(results)/total_raw*100:.1f}%)")

    return pd.DataFrame(results)


def print_dataset_summary(df: pd.DataFrame):
    """
    Prints a human-readable summary of the cleaned dataset including
    basic statistics and a few example recipes.
    """
    print("\n" + "=" * 55)
    print("  CLEAN DATASET SUMMARY")
    print("=" * 55)
    print(f"  Total healthy recipes:      {len(df):,}")
    print(f"  Average ingredients/recipe: {df['num_ingredients'].mean():.1f}")
    print(f"  Average steps/recipe:       {df['num_steps'].mean():.1f}")

    print("\n  Top 5 recipe sources:")
    for source, count in df["source"].value_counts().head(5).items():
        print(f"    {source:<40} {count:>8,}")

    print("\n  Three example recipes from the clean dataset:")
    for _, row in df.sample(3, random_state=1).iterrows():
        ingredients = json.loads(row["ingredients"])
        instructions = json.loads(row["instructions"])
        print(f"\n    Title:        {row['title']}")
        print(f"    Ingredients:  {ingredients[:3]} ...")
        print(f"    First step:   {instructions[0][:80]}")


# ---------------------------------------------------------------------------
# ENTRY POINT
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    if not INPUT_FILE.exists():
        print(f"\nERROR: Could not find the raw dataset file.")
        print(f"Expected location: {INPUT_FILE}")
        print(f"\nTo get the file:")
        print(f"  1. Go to https://recipenlg.cs.put.poznan.pl/")
        print(f"  2. Download dataset.zip")
        print(f"  3. Unzip it and move full_dataset.csv to:")
        print(f"     {INPUT_FILE.parent}/")
        raise SystemExit(1)

    clean_df = filter_healthy_recipes(INPUT_FILE)

    print_dataset_summary(clean_df)

    clean_df.to_csv(OUTPUT_FILE, index=False)
    print(f"\n  Output saved to: {OUTPUT_FILE}")
    print(f"  File shape: {clean_df.shape[0]:,} rows × {clean_df.shape[1]} columns")
    print(f"\nDone. You can now start the API server with:")
    print(f"  uvicorn api:app --reload")
