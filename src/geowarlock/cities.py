"""The 28 cities the models were trained on, and helpers to label test images.

The order of CITIES is the order of the classifier's outputs, so it must match
the order used at training time (the alphabetical order of the dataset folders).
"""

CITIES = [
    "amsterdam", "athens", "austin", "bangkok", "bengaluru", "berlin", "boston",
    "budapest", "buenosaires", "cph", "goa", "helsinki", "kampala", "london",
    "manila", "melbourne", "miami", "moscow", "ottawa", "paris", "phoenix",
    "saopaulo", "sf", "stockholm", "tokyo", "toronto", "trondheim", "zurich",
]

# Two-letter filename prefixes used in test_images/ (e.g. "sp3.png" is São Paulo).
CITY_CODES = {
    "am": "amsterdam", "at": "athens", "au": "austin", "bk": "bangkok",
    "be": "bengaluru", "br": "berlin", "bo": "boston", "bu": "budapest",
    "ba": "buenosaires", "co": "cph", "go": "goa", "he": "helsinki",
    "kp": "kampala", "lo": "london", "ma": "manila", "me": "melbourne",
    "mi": "miami", "mo": "moscow", "ot": "ottawa", "pa": "paris",
    "ph": "phoenix", "sp": "saopaulo", "sf": "sf", "st": "stockholm",
    "tk": "tokyo", "to": "toronto", "tr": "trondheim", "zu": "zurich",
}

CONTINENTS = {
    "saopaulo": "South America", "buenosaires": "South America",
    "miami": "North America", "sf": "North America", "ottawa": "North America",
    "austin": "North America", "boston": "North America",
    "phoenix": "North America", "toronto": "North America",
    "amsterdam": "Europe", "helsinki": "Europe", "athens": "Europe",
    "paris": "Europe", "budapest": "Europe", "berlin": "Europe", "cph": "Europe",
    "london": "Europe", "moscow": "Europe", "stockholm": "Europe",
    "trondheim": "Europe", "zurich": "Europe",
    "bangkok": "Asia", "tokyo": "Asia", "goa": "Asia", "manila": "Asia",
    "bengaluru": "Asia",
    "kampala": "Africa",
    "melbourne": "Oceania",
}

DISPLAY_NAMES = {
    "buenosaires": "Buenos Aires", "cph": "Copenhagen", "saopaulo": "São Paulo",
    "sf": "San Francisco",
}


def display_name(city: str) -> str:
    return DISPLAY_NAMES.get(city, city.capitalize())

# Approximate city-center coordinates (lat, lon), for the map in the web viewer.
COORDINATES = {
    "amsterdam": (52.37, 4.90), "athens": (37.98, 23.73), "austin": (30.27, -97.74),
    "bangkok": (13.76, 100.50), "bengaluru": (12.97, 77.59), "berlin": (52.52, 13.40),
    "boston": (42.36, -71.06), "budapest": (47.50, 19.04), "buenosaires": (-34.60, -58.38),
    "cph": (55.68, 12.57), "goa": (15.30, 74.12), "helsinki": (60.17, 24.94),
    "kampala": (0.35, 32.58), "london": (51.51, -0.13), "manila": (14.60, 120.98),
    "melbourne": (-37.81, 144.96), "miami": (25.76, -80.19), "moscow": (55.76, 37.62),
    "ottawa": (45.42, -75.70), "paris": (48.86, 2.35), "phoenix": (33.45, -112.07),
    "saopaulo": (-23.55, -46.63), "sf": (37.77, -122.42), "stockholm": (59.33, 18.07),
    "tokyo": (35.68, 139.69), "toronto": (43.65, -79.38), "trondheim": (63.43, 10.40),
    "zurich": (47.37, 8.54),
}
