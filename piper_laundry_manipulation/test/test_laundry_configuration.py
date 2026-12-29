from pathlib import Path

from piper_laundry_manipulation.configuration import load_recipes, perception_classes


ROOT = Path(__file__).resolve().parents[1]


def test_laundrynest_recipes_match_checkpoint_classes():
    recipes = load_recipes(ROOT / 'config' / 'laundry_grasp_recipes.yaml')
    assert list(recipes) == ['basket', 'collar', 'crumpled_shirt']
    assert perception_classes(recipes) == ['basket', 'collar', 'crumpled_shirt']
    assert all(recipe['perception_enabled'] for recipe in recipes.values())
