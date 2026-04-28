"""
Chef Cam — Recipe Recommendation API
=====================================
This API receives a list of food ingredients detected by the camera
and returns healthy recipes that can be made with those ingredients.

HOW IT WORKS:
    1. The camera detects ingredients (e.g. chicken, broccoli, garlic).
    2. The frontend sends those ingredients to this API.
    3. The API scores every recipe in the dataset by how many of its
       ingredients the user already has (called "coverage score").
    4. The top matching recipes are returned as JSON.

SETUP — run these commands once before starting the server:
    pip3 install fastapi uvicorn pandas requests

STARTING THE SERVER:
    cd ~/Documents/FIT5120/receta
    uvicorn api:app --reload

    The server runs at: http://localhost:8000
    Interactive docs:   http://localhost:8000/docs  ← open this in your browser

IMAGES (optional):
    Recipe images are fetched from Pexels (https://www.pexels.com/api/).
    To enable images:
        1. Create a free account at https://www.pexels.com/api/
        2. Copy your API key
        3. Before starting the server, run:
               export PEXELS_API_KEY="your_key_here"
    If no key is set, image_url will be null in all responses.

ENDPOINTS:
    GET /health
        Returns the number of recipes loaded. Use this to confirm the API is running.
        Example: http://localhost:8000/health

    GET /recipes?ingredients=chicken,broccoli,garlic
        Returns the recipes that best match the given ingredients.
        Parameters:
            ingredients  (required) Comma-separated list of ingredients from the camera.
            limit        (optional) How many recipes to return. Default: 10. Max: 50.
            min_coverage (optional) Minimum fraction of recipe ingredients the user
                         must have. Default: 0.3 (30%). Range: 0.0 to 1.0.
        Example: http://localhost:8000/recipes?ingredients=chicken,garlic&limit=5

    GET /recipe/{index}
        Returns one specific recipe by its position number in the dataset.
        Example: http://localhost:8000/recipe/42

REQUIREMENTS:
    - Python 3.8 or higher
    - The file healthy_recipes.csv must be in the same folder as this script.
      Run recipenlg_downloader.py first to generate it.
"""

import os
import re
import json
import pandas as pd
import requests as http_requests
from pathlib import Path
from fastapi import FastAPI, Query, HTTPException
from fastapi.responses import RedirectResponse
from fastapi.middleware.cors import CORSMiddleware


# ---------------------------------------------------------------------------
# APPLICATION SETUP
# ---------------------------------------------------------------------------

app = FastAPI(
    title="Chef Cam — Recipe API",
    description=(
        "Returns healthy recipes based on ingredients detected by the camera. "
        "Each recipe is scored by how many of its ingredients the user already has."
    ),
    version="1.0.0",
)

# Allow the frontend (running on any domain) to call this API.
# CORS (Cross-Origin Resource Sharing) is a browser security rule that blocks
# requests from one website to another unless the server explicitly allows it.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],   # accept requests from any website
    allow_methods=["*"],   # allow GET, POST, OPTIONS, etc.
    allow_headers=["*"],
)


# ---------------------------------------------------------------------------
# IMAGE SUPPORT (Pexels API)
# ---------------------------------------------------------------------------
# Pexels is a free stock photo service. We use it to find a food photo
# that matches each recipe's main ingredient.
# Images are cached in memory so the same food word is only looked up once.

PEXELS_API_KEY: str = os.getenv("PEXELS_API_KEY", "")
_image_cache: dict = {}  # { "chicken": "https://...", "salmon": None, ... }

# Common food words used to pick the best search term for a recipe title.
# The list is ordered by specificity — more specific terms come first.
_FOOD_KEYWORDS = [
    "salmon", "tuna", "shrimp", "lobster", "crab", "cod", "tilapia",
    "chicken", "turkey", "beef", "pork", "lamb", "duck", "veal",
    "tofu", "tempeh", "lentil", "chickpea", "bean", "quinoa",
    "pasta", "noodle", "rice", "risotto",
    "soup", "stew", "chili", "curry",
    "salad", "wrap", "sandwich", "burger",
    "broccoli", "spinach", "kale", "zucchini", "eggplant", "asparagus",
    "tomato", "potato", "carrot", "onion", "mushroom", "corn", "avocado",
    "egg", "cheese", "yogurt",
]


def _get_main_food_keyword(title: str) -> str:
    """
    Finds the most recognizable food word in a recipe title so we can
    search for a matching photo.

    Example: "Baked Lemon Herb Salmon with Asparagus" → "salmon"
             "Greek Salad with Feta"                  → "salad"
             "Mystery Dish"                           → "food" (fallback)
    """
    title_lower = title.lower()
    for keyword in _FOOD_KEYWORDS:
        if keyword in title_lower:
            return keyword
    # Fallback: use the longest word in the title (usually the food name)
    words = sorted(title_lower.split(), key=len, reverse=True)
    meaningful = [w for w in words if len(w) > 3]
    return meaningful[0] if meaningful else "food"


def _fetch_image_url(recipe_title: str) -> str | None:
    """
    Returns a photo URL for the given recipe title by searching Pexels.

    Results are cached in memory — the same food type is only looked up
    once per server session, not once per recipe. This keeps the API fast
    and avoids hitting Pexels rate limits.

    Returns None if:
        - No PEXELS_API_KEY is set in the environment
        - The Pexels request fails for any reason
    """
    if not PEXELS_API_KEY:
        return None

    keyword = _get_main_food_keyword(recipe_title)

    if keyword in _image_cache:
        return _image_cache[keyword]

    try:
        response = http_requests.get(
            "https://api.pexels.com/v1/search",
            headers={"Authorization": PEXELS_API_KEY},
            params={
                "query": f"{keyword} food dish",
                "per_page": 1,
                "orientation": "landscape",
            },
            timeout=5,
        )
        photos = response.json().get("photos", [])
        url = photos[0]["src"]["medium"] if photos else None
    except Exception:
        url = None

    _image_cache[keyword] = url
    return url


# ---------------------------------------------------------------------------
# LOAD THE RECIPE DATASET
# ---------------------------------------------------------------------------
# The CSV file is loaded once when the server starts.
# Loading it on every request would be extremely slow (the file is ~800MB).

CSV_PATH = Path(__file__).parent / "healthy_recipes.csv"


def _strip_quantity_and_unit(ingredient_line: str) -> str:
    """
    Removes the quantity and unit of measure from an ingredient line so
    only the food name remains. This makes ingredient matching more flexible.

    Examples:
        "2 cups cooked brown rice"  →  "cooked brown rice"
        "3 cloves garlic"           →  "garlic"
        "200 g chicken breast"      →  "chicken breast"
        "1 lemon"                   →  "lemon"

    Note: single-letter units like "g" (grams) and "l" (litres) are only
    stripped if followed by a space or end of string, to avoid accidentally
    removing the first letter of a food name (e.g. "garlic" → "arlic").
    """
    cleaned = re.sub(
        r"^[\d\s/½⅓⅔¼¾⅛⅜⅝⅞().-]+\s*"
        r"(?:cups?|tbsp?|tsp?|oz|lbs?|kg|ml|cloves?|slices?|pieces?"
        r"|cans?|packages?|bunches?|heads?|large|medium|small"
        r"|g(?=\s|,|$)|l(?=\s|,|$))?"
        r"\s*",
        "",
        ingredient_line,
        flags=re.IGNORECASE,
    ).strip().lower()
    return cleaned


def load_recipes() -> pd.DataFrame:
    """
    Reads healthy_recipes.csv into memory and pre-processes ingredient lists
    so they are ready for fast matching at request time.

    Raises FileNotFoundError if the CSV does not exist.
    Run recipenlg_downloader.py first to generate it.
    """
    if not CSV_PATH.exists():
        raise FileNotFoundError(
            f"\n\nDataset not found at: {CSV_PATH}\n"
            "Please run recipenlg_downloader.py first to generate healthy_recipes.csv.\n"
        )

    df = pd.read_csv(CSV_PATH)

    # Parse the ingredient lists from their JSON string format back to Python lists.
    # In the CSV they are stored as: '["2 cups flour", "1 egg", ...]'
    df["ingredients_list"] = df["ingredients"].apply(
        lambda x: json.loads(x) if isinstance(x, str) else []
    )

    # Create a second list with quantities and units removed.
    # This is what we use for matching — "2 cups flour" becomes "flour".
    df["ingredient_names"] = df["ingredients_list"].apply(
        lambda items: [_strip_quantity_and_unit(item) for item in items]
    )

    return df


DF = load_recipes()
print(f"✅ Loaded {len(DF):,} healthy recipes and ready to serve.")


# ---------------------------------------------------------------------------
# COVERAGE SCORE
# ---------------------------------------------------------------------------

def compute_coverage(recipe_ingredient_names: list, user_ingredients_set: set) -> float:
    """
    Calculates what fraction of a recipe's ingredients the user already has.

    This is called the "coverage score":
        - 1.0 means the user has ALL the recipe's ingredients
        - 0.5 means the user has HALF the recipe's ingredients
        - 0.0 means the user has NONE of the recipe's ingredients

    The matching is flexible: "garlic cloves" matches a user ingredient of "garlic",
    and "garlic" also matches a recipe ingredient of "roasted garlic cloves".

    Arguments:
        recipe_ingredient_names  List of ingredient names (quantities already removed).
        user_ingredients_set     Set of ingredient strings from the camera (lowercase).

    Returns a float between 0.0 and 1.0.
    """
    if not recipe_ingredient_names:
        return 0.0

    matched = sum(
        1 for name in recipe_ingredient_names
        if any(user_word in name or name in user_word for user_word in user_ingredients_set)
    )
    return round(matched / len(recipe_ingredient_names), 3)


# ---------------------------------------------------------------------------
# API ENDPOINTS
# ---------------------------------------------------------------------------

@app.get("/", include_in_schema=False)
def root():
    """Visiting the root URL redirects to the interactive API documentation."""
    return RedirectResponse(url="/docs")


@app.get("/health", summary="Health check")
def health_check():
    """
    Confirms the API is running and shows how many recipes are loaded.
    Use this to verify the server started correctly.

    Example response:
        { "status": "ok", "recipes_loaded": 1017226 }
    """
    return {"status": "ok", "recipes_loaded": len(DF)}


@app.get("/recipes", summary="Find recipes by ingredients")
def get_recipes(
    ingredients: str = Query(
        ...,
        description=(
            "Comma-separated list of ingredients detected by the camera. "
            "Example: chicken,broccoli,garlic"
        ),
    ),
    limit: int = Query(
        default=10,
        ge=1,
        le=50,
        description="How many recipes to return. Minimum: 1. Maximum: 50. Default: 10.",
    ),
    min_coverage: float = Query(
        default=0.3,
        ge=0.0,
        le=1.0,
        description=(
            "Minimum coverage score a recipe must have to appear in results. "
            "0.3 means the user must have at least 30% of the recipe's ingredients. "
            "Lower this value to get more results; raise it for stricter matches. "
            "Default: 0.3"
        ),
    ),
):
    """
    Returns the recipes that best match the detected ingredients, sorted
    from best match to worst match.

    **How recipes are scored:**
    Each recipe gets a "coverage score" — the fraction of its ingredients
    that the user already has. A recipe needing 10 ingredients where the
    user has 7 of them scores 0.70 (70% coverage).

    **Parameters:**
    - **ingredients**: comma-separated ingredient names from the camera
    - **limit**: maximum number of recipes to return (1–50)
    - **min_coverage**: minimum coverage score (0.0–1.0, default 0.3)

    **Example call:**
    `GET /recipes?ingredients=chicken,broccoli,garlic&limit=5&min_coverage=0.4`
    """
    # Split the comma-separated string into a list and remove whitespace
    user_ingredients = [item.strip() for item in ingredients.split(",") if item.strip()]

    if not user_ingredients:
        raise HTTPException(
            status_code=400,
            detail="No ingredients provided. Please send at least one ingredient.",
        )

    user_set = {ingredient.lower() for ingredient in user_ingredients}

    # Calculate how well each recipe matches the user's ingredients.
    # We do this without modifying the global dataset (DF) to keep the
    # API safe when multiple users make requests at the same time.
    coverage_scores = DF["ingredient_names"].apply(
        lambda names: compute_coverage(names, user_set)
    )

    mask = coverage_scores >= min_coverage
    filtered = DF[mask].copy()
    filtered["_coverage"] = coverage_scores[mask]
    top_results = filtered.sort_values("_coverage", ascending=False).head(limit)

    if top_results.empty:
        return {
            "query": user_ingredients,
            "results_found": 0,
            "recipes": [],
            "tip": (
                f"No recipes found with a coverage score of {min_coverage} or higher. "
                f"Try lowering min_coverage (e.g. min_coverage=0.1) to get more results."
            ),
        }

    recipes = []
    for _, row in top_results.iterrows():
        recipes.append({
            "title":           row["title"],
            "coverage_score":  row["_coverage"],
            "num_ingredients": int(row["num_ingredients"]),
            "num_steps":       int(row["num_steps"]),
            "ingredients":     row["ingredients_list"],
            "instructions":    (
                json.loads(row["instructions"])
                if isinstance(row["instructions"], str)
                else []
            ),
            "source":          row["source"] if pd.notna(row.get("source")) else "",
            "image_url":       _fetch_image_url(row["title"]),
        })

    return {
        "query":         user_ingredients,
        "results_found": len(recipes),
        "recipes":       recipes,
    }


@app.get("/recipe/{index}", summary="Get one recipe by index")
def get_recipe_by_index(index: int):
    """
    Returns a single recipe identified by its row number in the dataset.

    The index starts at 0 (first recipe) and goes up to the total number
    of recipes minus one. You can get the total from the /health endpoint.

    Returns 404 if the index is out of range.

    **Example call:** `GET /recipe/42`
    """
    if index < 0 or index >= len(DF):
        raise HTTPException(
            status_code=404,
            detail=(
                f"Recipe index {index} does not exist. "
                f"Valid range is 0 to {len(DF) - 1}."
            ),
        )

    row = DF.iloc[index]
    return {
        "index":           index,
        "title":           row["title"],
        "num_ingredients": int(row["num_ingredients"]),
        "num_steps":       int(row["num_steps"]),
        "ingredients":     row["ingredients_list"],
        "instructions":    (
            json.loads(row["instructions"])
            if isinstance(row["instructions"], str)
            else []
        ),
        "source":          row["source"] if pd.notna(row.get("source")) else "",
        "image_url":       _fetch_image_url(row["title"]),
    }
