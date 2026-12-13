import os
import sys
import json
import time
import requests
from dotenv import load_dotenv
from pydantic import BaseModel, Field
from google import genai
from google.genai import types

# Load secret keys safely from local .env file (never committed to GitHub)
load_dotenv()

# Force UTF-8 console output on Windows so special characters never crash
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

# =====================================================================
# 1. DEFINE STRICT OUTPUT SCHEMA FOR GEMINI (Matches Frontend Exactly)
# =====================================================================
class SubScore(BaseModel):
    label: str = Field(description="Name of the sub-metric (e.g., 'Coffee Craft', 'Wi-Fi & Work', '4K Projection')")
    score: float = Field(description="Score out of 10.0 based on review sentiment")

class AIPlaceAnalysis(BaseModel):
    badge: str = Field(description="Short 2-3 word accolade, e.g., 'Top Specialty Coffee' or 'Best Dolby Atmos'")
    vibes: list[str] = Field(description="3 to 4 filter tags like 'Work-Friendly', 'Specialty Coffee', 'Late Night'")
    sub_scores: list[SubScore] = Field(description="Exactly 3 category-specific sub-scores out of 10")
    must_try: list[str] = Field(description="Top 3 specific items, dishes, or screen experiences mentioned")
    the_good: str = Field(description="1 concise sentence summarizing what locals genuinely love")
    the_catch: str = Field(description="1 honest sentence on flaws: weekend waiting, parking, noise, or pricing")
    sentiment_bonus: float = Field(description="Adjustment between -0.4 and +0.4 based on Reddit honesty vs hype")

# =====================================================================
# 2. BAYESIAN TRUESCORE FORMULA
# =====================================================================
def calculate_bayesian_score(rating: float, reviews: int, min_reviews: int = 250, city_avg: float = 4.25) -> float:
    """
    Prevents a new place with ten 5-star reviews from beating a legend with 3,000 reviews.
    Converts a 5-star scale into a calibrated 10-point TrueScore.
    """
    weighted_5_star = (reviews / (reviews + min_reviews)) * rating + (min_reviews / (reviews + min_reviews)) * city_avg
    return round(weighted_5_star * 2.0, 2)

# =====================================================================
# 3. FREE REDDIT (r/surat) HARVESTER (No Paid API Required)
# =====================================================================
def fetch_reddit_surat_chatter(place_name: str, limit: int = 6) -> str:
    """Fetches real posts and top comments from r/surat mentioning the venue."""
    headers = {"User-Agent": "SuratCuratedHarvester/1.0 (Local Discovery Project)"}
    url = f"https://www.reddit.com/r/surat/search.json?q={requests.utils.quote(place_name)}&restrict_sr=1&sort=relevance&limit={limit}"
    
    snippets = []
    try:
        resp = requests.get(url, headers=headers, timeout=10)
        if resp.status_code == 200:
            posts = resp.json().get("data", {}).get("children", [])
            for post in posts:
                pdata = post.get("data", {})
                title = pdata.get("title", "")
                selftext = pdata.get("selftext", "")
                permalink = pdata.get("permalink", "")
                if title:
                    snippets.append(f"Post: {title} - {selftext[:200]}")
                
                if permalink:
                    c_url = f"https://www.reddit.com{permalink}.json?limit=4"
                    c_resp = requests.get(c_url, headers=headers, timeout=8)
                    if c_resp.status_code == 200 and isinstance(c_resp.json(), list) and len(c_resp.json()) > 1:
                        comments = c_resp.json()[1].get("data", {}).get("children", [])
                        for c in comments[:3]:
                            body = c.get("data", {}).get("body", "")
                            if body and body != "[deleted]":
                                snippets.append(f"  Comment: {body[:220]}")
                    time.sleep(1.0)
    except Exception as e:
        print(f"  [!] Reddit fetch warning for {place_name}: {e}")
    
    return "\n".join(snippets) if snippets else "No specific Reddit complaints; rely on baseline review snippets."

# =====================================================================
# 4. EXPANDED SURAT SEED VENUES (24 Top Spots Across 8 Popular Areas)
# =====================================================================
SEED_PLACES = [
    # --- CAFÉS (8 SPOTS) ---
    {
        "id": "cafe-meraki",
        "name": "Meraki The Coffee House",
        "category": "cafes",
        "zone": "Vesu / VIP Road",
        "price_label": "₹600 for two",
        "google_rating": 4.6,
        "google_reviews": 1950,
        "sample_google_reviews": [
            "Best specialty coffee in Surat, their Vietnamese cold brew and V60 pour-overs are super consistent.",
            "Great place to bring a laptop on weekday afternoons. Fast Wi-Fi and plenty of plug points.",
            "Gets way too loud and crowded on Saturday evenings; parking outside SNS Platina on Vesu road is tough."
        ]
    },
    {
        "id": "cafe-tibco",
        "name": "Tibco The Roastery",
        "category": "cafes",
        "zone": "Piplod / Dumas Rd",
        "price_label": "₹450 for two",
        "google_rating": 4.6,
        "google_reviews": 2100,
        "sample_google_reviews": [
            "In-house roasted beans at honest everyday prices, brisk service, and a buzzing evening hangout culture.",
            "Spanish Iced Latte and Roasted Hazelnut Frappe never miss.",
            "Outdoor seating is warm during peak summer afternoons; limited indoor desk seating for long laptop sessions."
        ]
    },
    {
        "id": "cafe-bungalow",
        "name": "The Bungalow Cafe",
        "category": "cafes",
        "zone": "Vesu / VIP Road",
        "price_label": "₹800 for two",
        "google_rating": 4.5,
        "google_reviews": 2400,
        "sample_google_reviews": [
            "Lush converted-bungalow greenery, breezy outdoor courtyard, and great wood-fired pizzas.",
            "Love the Affogato and evening vibe with friends.",
            "Ambient noise is lively in the evenings—better for group hangouts than quiet laptop calls."
        ]
    },
    {
        "id": "cafe-zerogravity",
        "name": "Zero Gravity Coffee",
        "category": "cafes",
        "zone": "Althan / Bhimrad",
        "price_label": "₹550 for two",
        "google_rating": 4.7,
        "google_reviews": 1200,
        "sample_google_reviews": [
            "Minimalist aesthetic in Althan with serious espresso calibration, single-origin pour-overs, and peaceful afternoon seating.",
            "Cranberry Espresso Tonic and Cortado are dialed in properly.",
            "Food menu is focused on light bakes and sandwiches rather than full meals."
        ]
    },
    {
        "id": "cafe-devilla",
        "name": "De' Villa Garden Restro Lounge",
        "category": "cafes",
        "zone": "Vesu / VIP Road",
        "price_label": "₹850 for two",
        "google_rating": 4.5,
        "google_reviews": 1700,
        "sample_google_reviews": [
            "Spacious open-air cabanas and manicured lawn seating that stays lively late into the night for big friend groups.",
            "Peri-Peri Fondue and Belgian Mocha Shake are solid crowd-pleasers.",
            "More of a lounge/bistro experience than a specialty coffee roastery; service slows down on Sunday nights."
        ]
    },
    {
        "id": "cafe-koffeeteriia",
        "name": "Koffeeteriia",
        "category": "cafes",
        "zone": "Adajan / Pal",
        "price_label": "₹500 for two",
        "google_rating": 4.5,
        "google_reviews": 1350,
        "sample_google_reviews": [
            "Reliable neighborhood coffee spot in Adajan/Pal with cozy indoor seating and good cold brews.",
            "Friendly baristas who actually know how to dial in espresso without burning the milk.",
            "Compact seating area fills up quickly on weekend evenings."
        ]
    },
    {
        "id": "cafe-demeet",
        "name": "Cafe De Meet",
        "category": "cafes",
        "zone": "Ghod Dod / Parle Point",
        "price_label": "₹550 for two",
        "google_rating": 4.5,
        "google_reviews": 1800,
        "sample_google_reviews": [
            "Central Parle Point location with cozy courtyard vibes, great iced teas, and hearty café comfort plates.",
            "Classic hangout spot for college students and evening catch-ups.",
            "Parking along Ghod Dod Road requires patience during evening shopping rush."
        ]
    },
    {
        "id": "cafe-livestory",
        "name": "Livestory Coffee & Kitchen",
        "category": "cafes",
        "zone": "City Light / Athwa",
        "price_label": "₹700 for two",
        "google_rating": 4.6,
        "google_reviews": 1300,
        "sample_google_reviews": [
            "Warm sunlit interiors in City Light with strong Wi-Fi, smooth flat whites, and solid sourdough toasts.",
            "Great workspace café during weekdays.",
            "Slightly pricier than quick-service coffee bars; weekend brunch tables have a short wait."
        ]
    },

    # --- RESTAURANTS (8 SPOTS) ---
    {
        "id": "rest-radhe",
        "name": "Radhe Dhokla",
        "category": "restaurants",
        "zone": "Adajan / Pal",
        "price_label": "₹300 for two",
        "google_rating": 4.6,
        "google_reviews": 7200,
        "sample_google_reviews": [
            "Unbeatable authentic Surti butter/cheese locho, live piping-hot nylon dhokla, and lightning-fast turnover.",
            "Best value authentic Surti breakfast and snack institution in the city.",
            "Casual quick-service seating; expect a 10-15 minute token wait on Sunday mornings."
        ]
    },
    {
        "id": "rest-kansar",
        "name": "Kansar Gujarati Thali",
        "category": "restaurants",
        "zone": "Ring Road / Nanpura",
        "price_label": "₹750 for two",
        "google_rating": 4.6,
        "google_reviews": 9400,
        "sample_google_reviews": [
            "Decades-old gold standard for authentic Surti-Gujarati thali—freshly steamed farsan, seasonal undhiyu, and warm service.",
            "Consistent heritage flavors near Ring Road.",
            "Classic old-Surat building access; lunchtime queues peak around 1:15 PM."
        ]
    },
    {
        "id": "rest-1990",
        "name": "1990 By Crazy Bite",
        "category": "restaurants",
        "zone": "Piplod / Dumas Rd",
        "price_label": "₹1,250 for two",
        "google_rating": 4.6,
        "google_reviews": 3100,
        "sample_google_reviews": [
            "Rich, ultra-consistent North Indian gravies like Paneer Lababdar and Dal Bukhara with polished family service.",
            "Backed by Crazy Bite's decades-old catering pedigree so quality never drops.",
            "30 to 40 minute waiting queue outside on Saturday and Sunday dinners if you arrive after 8:15 PM."
        ]
    },
    {
        "id": "rest-oran",
        "name": "Oran The Gourmet Kitchen",
        "category": "restaurants",
        "zone": "Adajan / Pal",
        "price_label": "₹1,400 for two",
        "google_rating": 4.6,
        "google_reviews": 1500,
        "sample_google_reviews": [
            "Stunning Mediterranean-inspired interiors in Pal with standout Burmese Khao Suey and dim sums.",
            "Great date-night and celebratory dinner atmosphere.",
            "Premium pricing around ₹1,400 for two and indoor acoustics can get loud when full on weekends."
        ]
    },
    {
        "id": "rest-gopallocho",
        "name": "Gopal Locho",
        "category": "restaurants",
        "zone": "Ghod Dod / Parle Point",
        "price_label": "₹250 for two",
        "google_rating": 4.5,
        "google_reviews": 6800,
        "sample_google_reviews": [
            "The legendary birthplace of Surti Locho—velvety steamed gram-flour texture topped with signature green chutney and sev.",
            "Unmatched morning breakfast staple near Athwa Gate.",
            "No-frills street-front setup; go before 11 AM for the freshest batch."
        ]
    },
    {
        "id": "rest-sasumaa",
        "name": "Sasumaa Gujarati Thali",
        "category": "restaurants",
        "zone": "Varachha / Katargam",
        "price_label": "₹700 for two",
        "google_rating": 4.5,
        "google_reviews": 8900,
        "sample_google_reviews": [
            "Relentless Surti hospitality with rotating seasonal farsan, undhiyu, and zero drop in speed even during peak lunch.",
            "Generous unlimited thali portions at a very fair price.",
            "Brisk thali-hall pace isn't meant for slow 2-hour lingering conversations."
        ]
    },
    {
        "id": "rest-saffron",
        "name": "Saffron Restaurant",
        "category": "restaurants",
        "zone": "Vesu / VIP Road",
        "price_label": "₹1,150 for two",
        "google_rating": 4.5,
        "google_reviews": 3400,
        "sample_google_reviews": [
            "Dependable upscale dining on VIP Road with smoky tandoori platters, rich gravies, and spacious family tables.",
            "Consistent Paneer Tikka Masala and Subz Dum Biryani.",
            "Heavy weekend dinner rush on VIP Road; pre-booking saves 25 minutes."
        ]
    },
    {
        "id": "rest-spicevilla",
        "name": "Spice Villa",
        "category": "restaurants",
        "zone": "City Light / Athwa",
        "price_label": "₹1,100 for two",
        "google_rating": 4.5,
        "google_reviews": 2800,
        "sample_google_reviews": [
            "Dependable multi-cuisine and sizzler favorite in City Light for large family dinners.",
            "Consistent taste across Punjabi, sizzlers, and mocktails.",
            "Valet parking gets busy during peak weekend dinner hours."
        ]
    },

    # --- MOVIE THEATERS (8 SPOTS) ---
    {
        "id": "mov-precia",
        "name": "Rajhans Precia Multiplex",
        "category": "theaters",
        "zone": "Vesu / VIP Road",
        "price_label": "₹250–₹480 / ticket",
        "google_rating": 4.7,
        "google_reviews": 3800,
        "sample_google_reviews": [
            "Crystal clear 4K laser projection and the Dolby Atmos bass actually shakes the recliner seats.",
            "Super luxurious 5-star hotel lobby and spotless washrooms.",
            "Popcorn and nachos at the counter are expensive on weekend night shows."
        ]
    },
    {
        "id": "mov-pvr",
        "name": "PVR RahulRaj Mall PXL",
        "category": "theaters",
        "zone": "Piplod / Dumas Rd",
        "price_label": "₹240–₹450 / ticket",
        "google_rating": 4.5,
        "google_reviews": 8400,
        "sample_google_reviews": [
            "Massive PXL auditorium offers the closest experience to IMAX scale in Surat, plus hassle-free basement parking.",
            "Great 3D brightness and surround calibration for action blockbusters.",
            "Mall outside the cinema is quiet, and PVR snack prices are famously high."
        ]
    },
    {
        "id": "mov-inox",
        "name": "INOX VR Mall Surat",
        "category": "theaters",
        "zone": "Piplod / Dumas Rd",
        "price_label": "₹230–₹420 / ticket",
        "google_rating": 4.6,
        "google_reviews": 9600,
        "sample_google_reviews": [
            "Spotless auditoriums and washrooms right inside VR Mall so you can pair a movie with shopping and dinner.",
            "Insignia laser screens have crisp contrast and comfortable seating.",
            "Weekend evening car queue to enter VR Mall basement parking can take 15-20 minutes."
        ]
    },
    {
        "id": "mov-flamingo",
        "name": "Rajhans Flamingo Multiplex",
        "category": "theaters",
        "zone": "Althan / Bhimrad",
        "price_label": "₹210–₹390 / ticket",
        "google_rating": 4.6,
        "google_reviews": 2600,
        "sample_google_reviews": [
            "Modern auditoriums with steep stadium sightlines, crisp laser projection, and smooth parking for Althan & Vesu crowds.",
            "Very clean seats and strong Dolby Atmos sound.",
            "Fewer surrounding shopping options compared to VR Mall."
        ]
    },
    {
        "id": "mov-cinepolis",
        "name": "Cinepolis Imperial Square Mall",
        "category": "theaters",
        "zone": "Adajan / Pal",
        "price_label": "₹200–₹380 / ticket",
        "google_rating": 4.5,
        "google_reviews": 6400,
        "sample_google_reviews": [
            "Most convenient multiplex for Adajan and Pal residents without crossing the river to Dumas Road.",
            "Good stadium seating sightlines and clean screens.",
            "Food court options in the mall are smaller compared to VR Mall."
        ]
    },
    {
        "id": "mov-loop",
        "name": "Loop Cinema",
        "category": "theaters",
        "zone": "Varachha / Katargam",
        "price_label": "₹170–₹320 / ticket",
        "google_rating": 4.6,
        "google_reviews": 2900,
        "sample_google_reviews": [
            "Surprising Dolby sound punch, spotless seats, and reasonable ticket pricing for Katargam and Varachha.",
            "Cleanest modern cinema option in North/East Surat.",
            "Traffic outside on Katargam main road peaks right after the 9 PM show lets out."
        ]
    },
    {
        "id": "mov-valentine",
        "name": "Valentine Multiplex",
        "category": "theaters",
        "zone": "Piplod / Dumas Rd",
        "price_label": "₹130–₹240 / ticket",
        "google_rating": 4.4,
        "google_reviews": 11200,
        "sample_google_reviews": [
            "Surat's classic hangout multiplex with open lawn area and tickets/snacks that cost half of luxury chains.",
            "Best budget movie outing for students and families.",
            "Screen brightness and acoustics in smaller audis aren't on par with Rajhans Precia or PVR PXL."
        ]
    },
    {
        "id": "mov-timecinema",
        "name": "Time Cinema",
        "category": "theaters",
        "zone": "City Light / Athwa",
        "price_label": "₹150–₹260 / ticket",
        "google_rating": 4.4,
        "google_reviews": 5100,
        "sample_google_reviews": [
            "Zero mall-maze hassle—park, grab affordable tickets and samosas, and walk straight into your seat in City Light.",
            "Convenient central location near Ghod Dod Road.",
            "Dual-screen scale without massive lobby lounges."
        ]
    }
]

# =====================================================================
# 5. MAIN AI ENRICHMENT PIPELINE
# =====================================================================
def build_surat_leaderboard():
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise ValueError("Missing GEMINI_API_KEY! Add GEMINI_API_KEY=your_key inside your local .env file.")
    
    client = genai.Client(api_key=api_key, http_options={"timeout": 45000})
    enriched_places = []

    candidate_models = [
        "gemini-3.5-flash-lite",
        "gemini-4-hydrogen",
        "gemini-3.8-flash",
        "gemini-3.6-flash",
        "gemini-3.1-flash-lite",
    ]

    for place in SEED_PLACES:
        print(f"[HARVEST] Harvesting & scoring: {place['name']} ({place['zone']})...")
        
        base_score = calculate_bayesian_score(place["google_rating"], place["google_reviews"])
        print(f"  -> Fetching r/surat discussions for {place['name']}...")
        reddit_text = fetch_reddit_surat_chatter(place["name"])
        print(f"  -> Reddit chatter collected ({len(reddit_text)} chars). Scoring with Gemini...")
        
        subscore_guide = {
            "cafes": "1. Coffee Craft, 2. Work/Wi-Fi Utility, 3. Vibe & Comfort",
            "restaurants": "1. Taste Consistency, 2. Value for Money, 3. Weekend Service",
            "theaters": "1. 4K Projection Clarity, 2. Dolby Sound & Acoustics, 3. Seat & F&B Value"
        }[place["category"]]

        prompt = f"""
        Analyze this venue in Surat, Gujarat for an honest, anti-hype local leaderboard:
        Venue: {place['name']} (Category: {place['category']}, Zone: {place['zone']})
        Google Rating: {place['google_rating']} ({place['google_reviews']} reviews)
        
        Google Review Samples:
        {json.dumps(place['sample_google_reviews'], indent=2)}
        
        Reddit (r/surat) Community Chatter:
        {reddit_text}
        
        Instructions:
        - Filter out generic praise and focus on concrete quality, utility, and honest flaws.
        - Provide the 3 sub_scores strictly using these labels: {subscore_guide}.
        """

        response = None
        for model_name in candidate_models:
            try:
                print(f"  -> Trying model: {model_name}...")
                response = client.models.generate_content(
                    model=model_name,
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        response_mime_type="application/json",
                        response_schema=AIPlaceAnalysis,
                        temperature=0.2,
                    ),
                )
                print(f"  -> Scored successfully with {model_name}!")
                break
            except Exception as err:
                print(f"  [!] {model_name} unavailable ({str(err)[:65]}...), trying next...")
                time.sleep(1.5)

        if response is None:
            raise RuntimeError(f"All Gemini models were temporarily overloaded for {place['name']}. Please try again in a minute.")
        
        ai_data = json.loads(response.text)
        final_true_score = round(min(9.9, max(1.0, base_score + ai_data["sentiment_bonus"])), 1)

        enriched_places.append({
            "id": place["id"],
            "name": place["name"],
            "category": place["category"],
            "zone": place["zone"],
            "price": place["price_label"],
            "budgetTier": "value" if any(k in place["price_label"] for k in ["130", "150", "170", "240", "250", "300", "450", "500", "550", "700", "750"]) else "premium",
            "trueScore": final_true_score,
            "googleRating": place["google_rating"],
            "googleReviews": place["google_reviews"],
            "vouches": int(place["google_reviews"] * 0.08),
            "overhyped": int(place["google_reviews"] * 0.012),
            **ai_data
        })
        time.sleep(1.5)

    with open("surat_places.json", "w", encoding="utf-8") as f:
        json.dump(enriched_places, f, indent=2, ensure_ascii=False)
    
    print("\n[SUCCESS] Saved all 24 enriched Surat venues to surat_places.json!")

if __name__ == "__main__":
    build_surat_leaderboard()