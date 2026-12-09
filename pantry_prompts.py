"""
pantry_prompts.py

Text descriptions of what each pantry category looks like. The CLIP /
SigLIP classifier compares the held item against these, so a category
can be recognised even with zero photos (Hygiene today).

Each category lists concrete items people actually donate. Every item is
put into a few sentence templates ("a photo of {}", ...) and the model
scores a category by how well the camera crop matches its best items.
Add items here to teach the app new things - no training needed.
"""

from __future__ import annotations

ITEMS = {
    "canned_goods": [
        "a can of soup", "a can of green beans", "a can of corn", "a can of black beans",
        "a can of kidney beans", "a can of chickpeas", "a can of tuna", "a can of chicken",
        "a can of diced tomatoes", "a can of tomato sauce", "a can of peas", "a can of carrots",
        "a can of fruit", "a can of peaches", "a can of pineapple", "a can of chili",
        "a can of ravioli", "a can of spaghetti", "a can of evaporated milk",
        "a can of vegetables", "a metal food can with a paper label", "a tin can",
        "a can of beef stew", "a can of sweet potatoes", "a can of mixed vegetables",
    ],
    "condiments_and_sauce": [
        "a bottle of ketchup", "a bottle of mustard", "a jar of mayonnaise",
        "a bottle of salad dressing", "a bottle of barbecue sauce", "a bottle of hot sauce",
        "a bottle of soy sauce", "a jar of pasta sauce", "a jar of salsa", "a jar of peanut butter",
        "a jar of jelly", "a jar of jam", "a bottle of syrup", "a bottle of cooking oil",
        "a bottle of vinegar", "a jar of pickles", "a squeeze bottle of sauce", "a jar of honey",
        "a bottle of teriyaki sauce", "a jar of alfredo sauce", "a glass jar of sauce",
    ],
    "grains_and_pasta": [
        "a box of spaghetti", "a box of pasta", "a bag of pasta", "a box of macaroni and cheese",
        "a bag of rice", "a box of rice", "a bag of dry beans", "a bag of lentils",
        "a box of cereal", "a canister of oatmeal", "a box of oatmeal packets", "a box of instant noodles",
        "a pack of ramen noodles", "a box of couscous", "a bag of egg noodles", "a box of grits",
        "a box of lasagna noodles", "a bag of quinoa", "a box of stuffing mix",
    ],
    "snacks": [
        "a bag of potato chips", "a bag of tortilla chips", "a bag of pretzels", "a bag of popcorn",
        "a box of crackers", "a sleeve of crackers", "a package of cookies", "a box of granola bars",
        "a granola bar", "a pack of fruit snacks", "a box of snack cakes", "a bag of trail mix",
        "a can of nuts", "a bag of peanuts", "a pouch of applesauce", "a cup of pudding",
        "a bag of candy", "a chocolate bar", "a bag of cheese puffs", "a box of cheese crackers",
        "a pack of peanut butter crackers", "a bag of animal crackers",
    ],
    "hygiene": [
        "a bottle of shampoo", "a bottle of conditioner", "a bottle of body wash",
        "a bar of soap", "a box of bar soap", "a bottle of hand soap", "a pump bottle of lotion",
        "a tube of toothpaste", "a toothbrush in a package", "a stick of deodorant",
        "a box of tampons", "a package of menstrual pads", "a pack of disposable razors",
        "a can of shaving cream", "a roll of toilet paper", "a pack of toilet paper",
        "a box of tissues", "a pack of baby wipes", "a package of diapers",
        "a bottle of mouthwash", "a container of dental floss", "a bottle of hand sanitizer",
        "a jar of petroleum jelly", "a bottle of laundry detergent", "a bottle of dish soap",
        "a stick of lip balm", "a package of cotton swabs", "a hairbrush or comb",
    ],
    "baking_mixes": [
        "a box of cake mix", "a box of brownie mix", "a box of muffin mix", "a box of pancake mix",
        "a box of cornbread mix", "a box of biscuit mix", "a bag of flour", "a bag of sugar",
        "a bag of brown sugar", "a box of baking soda", "a can of baking powder",
        "a canister of frosting", "a box of pudding mix", "a box of gelatin", "a bag of chocolate chips",
        "a box of cookie mix", "a bag of cornmeal", "a box of powdered sugar",
    ],
}

TEMPLATES = [
    "a photo of {}.",
    "a photo of {}, a grocery item.",
    "a person holding {}.",
]

# Short fallback used by the original version (kept for comparisons).
SIMPLE = {
    "canned_goods": ["a photo of a can of food"],
    "condiments_and_sauce": ["a photo of a bottle of sauce or condiment"],
    "grains_and_pasta": ["a photo of a box or bag of pasta, rice or cereal"],
    "snacks": ["a photo of a bag of chips or snack food"],
    "hygiene": ["a photo of a hygiene product like soap, shampoo or toothpaste"],
    "baking_mixes": ["a photo of a box of baking mix or flour"],
}


def item_prompts(class_key: str) -> list[list[str]]:
    """One list of template sentences per item, for `class_key`."""
    return [[t.format(item) for t in TEMPLATES] for item in ITEMS[class_key]]
