REQUIRED_BY_ROOM = {
    "Bedroom": ["Bed"],
    "Bathroom": ["Shower", "Bathtub"],
    "Kitchen": ["Fridge"],
    "LivingRoom": ["Sofa"],
    "Office": ["Desk"],
}

ROOM_FURNITURE_LIMITS = {
    "Bedroom": 5,
    "Bathroom": 3,
    "Kitchen": 5,
    "LivingRoom": 5,
    "Office": 5,
}

MIN_FURNITURE = 3
MAX_DUPLICATE_PER_FURNITURE = 2

VARIATION_SCORES = {"simple": 1, "medium": 2, "complex": 3}
