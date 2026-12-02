# jet_python_modules/jet/adapters/turftopic/examples/advanced/mock.py

from datetime import datetime, timedelta

# Static, diverse corpus covering Technology, Sports, Finance, and Science
# Increased size to ensure stability in clustering vectorizers
CORPUS = [
    "The stock market rose today due to strong tech earnings reports.",
    "New AI models are revolutionizing the software development industry.",
    "Football scores from the weekend league matches were surprising.",
    "Basketball playoffs are starting next week with high expectations.",
    "The new smartphone features a significantly better camera and battery life.",
    "AI is increasingly being used in healthcare diagnostics and patient care.",
    "Stock markets remain volatile due to ongoing inflation fears globally.",
    "Climate change protests are growing in size and frequency worldwide.",
    "New electric vehicle models were released by major manufacturers today.",
    "The pandemic has permanently shifted remote work trends in many sectors.",
    "Cryptocurrency regulations are being debated by lawmakers in several countries.",
    "Space exploration missions are now targeting Mars for future colonization.",
    "Tennis tournaments are seeing record attendance this season.",
    "Central banks are adjusting interest rates to combat economic instability.",
    "Renewable energy sources are becoming more cost-effective than fossil fuels.",
    "Machine learning algorithms are improving natural language processing tasks.",
    "Soccer teams are preparing for the upcoming international championship.",
    "Investors are cautious about the current real estate market trends.",
    "Environmental scientists are warning about rising sea levels.",
    "The latest graphics cards offer unprecedented performance for gaming.",
    "Global supply chains are recovering from recent disruptions.",
    "Quantum computing breakthroughs are promising faster processing speeds.",
    "Olympic athletes are training hard for the upcoming summer games.",
    "Housing prices continue to fluctuate in major metropolitan areas.",
    "Solar power installations are reaching record highs this year.",
    "Deep learning models are transforming image recognition capabilities.",
    "Cricket world cup matches are drawing millions of viewers globally.",
    "Inflation rates are stabilizing after months of economic uncertainty.",
    "Deforestation rates in the amazon rainforest are a growing concern.",
    "Virtual reality headsets are becoming more affordable for consumers.",
]

# Timestamps corresponding to the CORPUS above (spanning 2022-2023)
TIMESTAMPS = [
    datetime(2022, 1, 15),  # Tech/Finance
    datetime(2022, 2, 10),  # Tech/AI
    datetime(2022, 3, 5),  # Sports
    datetime(2022, 4, 20),  # Sports
    datetime(2022, 5, 12),  # Tech/Consumer
    datetime(2022, 6, 8),  # Health/AI
    datetime(2022, 7, 19),  # Finance
    datetime(2022, 8, 25),  # Environment
    datetime(2022, 9, 14),  # Auto/Tech
    datetime(2022, 10, 30),  # Work/Society
    datetime(2022, 11, 11),  # Finance/Crypto
    datetime(2022, 12, 5),  # Space/Science
    datetime(2023, 1, 22),  # Sports
    datetime(2023, 2, 18),  # Finance
    datetime(2023, 3, 9),  # Energy/Science
    datetime(2023, 4, 15),  # Tech/AI
    datetime(2023, 5, 28),  # Sports
    datetime(2023, 6, 14),  # Finance/Real Estate
    datetime(2023, 7, 7),  # Science/Environment
    datetime(2023, 8, 21),  # Tech/Gaming
    datetime(2023, 9, 12),  # Economy
    datetime(2023, 10, 5),  # Tech/Quantum
    datetime(2023, 11, 19),  # Sports/Olympics
    datetime(2023, 12, 2),  # Finance/Housing
    datetime(2024, 1, 14),  # Energy/Solar
    datetime(2024, 2, 8),  # Tech/Deep Learning
    datetime(2024, 3, 22),  # Sports/Cricket
    datetime(2024, 4, 10),  # Finance/Inflation
    datetime(2024, 5, 5),  # Environment/Deforestation
    datetime(2024, 6, 18),  # Tech/VR
]

# Larger corpus for dynamic modeling to ensure stability in time bins
LARGE_CORPUS = []
LARGE_TIMESTAMPS = []

# Generate 150 documents with clear temporal themes
for i in range(150):
    if i < 50:
        # Early 2022: Tech & AI Focus
        LARGE_CORPUS.append(
            "Smartphone releases and AI tech news are dominating headlines."
        )
        LARGE_TIMESTAMPS.append(datetime(2022, 1, 1) + timedelta(days=i * 4))
    elif i < 100:
        # Mid 2022: Finance & Climate Focus
        LARGE_CORPUS.append(
            "Stock market inflation and climate change protests are key topics."
        )
        LARGE_TIMESTAMPS.append(datetime(2022, 6, 1) + timedelta(days=(i - 50) * 4))
    else:
        # Late 2022/Early 2023: Space & EV Focus
        LARGE_CORPUS.append(
            "Electric vehicles and Mars space exploration missions are advancing."
        )
        LARGE_TIMESTAMPS.append(datetime(2023, 1, 1) + timedelta(days=(i - 100) * 4))
