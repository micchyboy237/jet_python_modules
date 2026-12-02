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

CORPUS_LG = CORPUS + [
    # Technology & AI
    "Machine learning algorithms are becoming increasingly efficient at processing natural language.",
    "Cloud computing services have seen a surge in demand from remote working enterprises.",
    "Cybersecurity experts warn of new phishing tactics targeting corporate email systems.",
    "The rollout of 5G networks is accelerating in major metropolitan areas worldwide.",
    "Virtual reality headsets are finding new applications in medical training simulations.",
    "Open source software communities are collaborating on large-scale infrastructure projects.",
    "Data privacy laws are being strengthened to protect user information online.",
    "Robotics companies are developing autonomous drones for delivery services.",
    "Blockchain technology is being explored for secure voting systems.",
    "Tech startups are focusing on green energy solutions for data centers.",
    # Finance & Economy
    "Global supply chain disruptions continue to impact manufacturing costs.",
    "Real estate markets are cooling down after years of rapid price increases.",
    "Central banks are considering digital currencies to modernize payment systems.",
    "Small businesses are struggling to recover from post-pandemic economic shifts.",
    "Investment firms are increasing their portfolios in renewable energy stocks.",
    "Inflation rates have stabilized but remain a concern for household budgets.",
    "The gig economy is expanding with new platforms for freelance workers.",
    "International trade agreements are being renegotiated to address tariff issues.",
    "Consumer confidence indices show mixed signals for the upcoming quarter.",
    "Financial analysts predict a slow but steady recovery for the tourism sector.",
    # Science & Environment
    "Astronomers have identified a potentially habitable exoplanet in a nearby star system.",
    "Marine biologists are studying the impact of microplastics on coral reefs.",
    "New solar panel technologies are achieving record-breaking efficiency levels.",
    "Geologists are monitoring seismic activity near active volcanic zones.",
    "Conservation efforts are helping to restore populations of endangered wildlife.",
    "Chemists have developed a new biodegradable plastic alternative.",
    "Space agencies are planning collaborative missions to explore Mars.",
    "Urban farming initiatives are gaining traction in densely populated cities.",
    "Researchers are investigating the link between gut health and mental well-being.",
    "Renewable energy sources now account for a significant portion of global power generation.",
    # Health & Medicine
    "Telemedicine services have become a standard option for routine medical consultations.",
    "Public health campaigns are promoting vaccination against seasonal flu variants.",
    "Mental health awareness programs are being integrated into workplace policies.",
    "Nutritionists emphasize the importance of a balanced diet for immune system support.",
    "Medical researchers are making progress in gene therapy for rare diseases.",
    "Fitness trackers are providing more accurate data on heart rate and sleep quality.",
    "Hospitals are adopting AI tools to assist in diagnostic imaging analysis.",
    "Pharmaceutical companies are racing to develop treatments for antibiotic-resistant bacteria.",
    "Community health centers are expanding services to underserved rural areas.",
    "Studies suggest that regular exercise can significantly reduce the risk of chronic diseases.",
    # Politics & Society
    "Local elections saw increased voter turnout due to new registration drives.",
    "International diplomats are meeting to discuss climate change mitigation strategies.",
    "Social media platforms are implementing stricter rules against misinformation.",
    "Education reforms are focusing on digital literacy and critical thinking skills.",
    "Human rights organizations are calling for justice in conflict zones.",
    "Urban planning committees are designing more pedestrian-friendly city centers.",
    "Immigration policies are being debated in legislative sessions across multiple countries.",
    "Community leaders are organizing events to promote cultural diversity and inclusion.",
    "Legal experts are analyzing the implications of new data protection regulations.",
    "Public transportation systems are undergoing upgrades to improve accessibility.",
    # Sports & Entertainment
    "The national football team is preparing for the upcoming international tournament.",
    "Streaming services are investing heavily in original content production.",
    "Professional esports leagues are attracting millions of viewers worldwide.",
    "Music festivals are returning with lineups featuring both classic and new artists.",
    "Olympic athletes are breaking records in track and field events.",
    "Movie studios are experimenting with interactive storytelling formats.",
    "Basketball playoffs have sparked intense rivalry among fan bases.",
    "Indie game developers are receiving recognition for innovative gameplay mechanics.",
    "Tennis stars are advocating for better mental health support in professional sports.",
    "Theater productions are incorporating virtual elements to enhance audience experience.",
    # Additional Mixed Topics to ensure >100 docs
    "The automotive industry is shifting towards electric vehicle production.",
    "Fashion brands are adopting sustainable materials in their clothing lines.",
    "Food delivery apps are introducing eco-friendly packaging options.",
    "Libraries are digitizing rare books to preserve historical knowledge.",
    "Architects are designing buildings with net-zero carbon footprints.",
    "Travel agencies are offering personalized itineraries for adventure seekers.",
    "Publishing houses are exploring audiobook formats for classic literature.",
    "Gaming consoles are integrating social features for multiplayer experiences.",
    "Coffee shops are sourcing beans from fair-trade certified farms.",
    "Museums are using augmented reality to bring exhibits to life.",
    "Insurance companies are using telematics to offer personalized premiums.",
    "Legal tech startups are automating contract review processes.",
    "HR departments are using AI to streamline recruitment workflows.",
    "Marketing teams are leveraging influencer partnerships for brand awareness.",
    "Supply chain managers are using blockchain for transparency.",
    "Educational institutions are offering more online certification courses.",
    "Retailers are using data analytics to optimize inventory management.",
    "Manufacturers are implementing predictive maintenance for machinery.",
    "Energy companies are investing in wind farm developments.",
    "Telecom providers are upgrading infrastructure for faster internet speeds.",
    "Healthcare providers are using wearable devices for patient monitoring.",
    "Government agencies are using open data for public service improvements.",
    "Non-profits are using social media for fundraising campaigns.",
    "Startups are focusing on solving urban mobility challenges.",
    "Corporations are setting ambitious goals for carbon neutrality.",
    "Researchers are studying the effects of remote work on productivity.",
    "Scientists are developing new methods for water purification.",
    "Engineers are creating smarter traffic light systems.",
    "Designers are focusing on user-centric interfaces for apps.",
    "Writers are exploring new genres in digital publishing.",
    "Chefs are experimenting with plant-based meat alternatives.",
    "Farmers are using precision agriculture techniques.",
    "Pilots are training with advanced flight simulators.",
    "Teachers are using gamification to engage students.",
]

# New corpus mixing generic topics with specific Named Entities (Persons, Orgs, Locations)
CORPUS_LG_ENTS = CORPUS_LG + [
    # Tech Entities
    "Elon Musk announced new features for Tesla's autonomous driving software.",
    "Tim Cook revealed the latest iPhone updates during the Apple keynote event.",
    "Satya Nadella discussed Microsoft's investment in OpenAI and generative AI.",
    "Mark Zuckerberg rebranded Facebook to Meta, focusing on the metaverse.",
    "Jensen Huang stated that NVIDIA chips are essential for modern AI training.",
    # Finance Entities
    "Jerome Powell signaled that the Federal Reserve might pause interest rate hikes.",
    "Warren Buffett's Berkshire Hathaway increased its stake in Japanese trading houses.",
    "Christine Lagarde warned the European Central Bank about persistent inflation risks.",
    "Jamie Dimon expressed caution about the US economic outlook in his annual letter.",
    "BlackRock launched a new spot Bitcoin ETF approved by the SEC.",
    # Political/Location Entities
    "Volodymyr Zelenskyy addressed the United Nations regarding the war in Ukraine.",
    "Xi Jinping hosted the Belt and Road Forum in Beijing for global leaders.",
    "Emmanuel Macron proposed new pension reforms leading to protests in Paris.",
    "Rishi Sunak faced criticism over his government's handling of the NHS strikes.",
    "Joe Biden signed the Inflation Reduction Act in Washington D.C.",
    # Science/Space Entities
    "NASA's James Webb Space Telescope captured images of distant galaxies.",
    "Jeff Bezos' Blue Origin successfully launched its newest crewed mission.",
    "CERN scientists reported potential anomalies in particle physics experiments.",
    "Greta Thunberg attended the COP28 climate summit in Dubai.",
    "Anthony Fauci reflected on his tenure leading the NIH during the pandemic.",
    # Sports/Culture Entities
    "Lionel Messi joined Inter Miami, boosting MLS attendance figures.",
    "Taylor Swift's Eras Tour became the highest-grossing tour in history.",
    "LeBron James surpassed Kareem Abdul-Jabbar as the NBA's all-time leading scorer.",
    "Oppenheimer directed by Christopher Nolan won multiple Academy Awards.",
    "Serena Williams retired from professional tennis after the US Open.",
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
