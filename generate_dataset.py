"""
=============================================================================
 Healthcare Patient Feedback — Synthetic Dataset Generator
=============================================================================
Generates ~2,000 realistic patient reviews spanning 2016-2020 across 8
hospital departments. Reviews are varied in length, tone, and topic to
simulate real-world healthcare feedback data.

Usage:
    python generate_dataset.py
=============================================================================
"""

import csv
import random
import os
from datetime import datetime, timedelta

random.seed(42)

# ── Configuration ──────────────────────────────────────────────────────────
NUM_REVIEWS = 2000
OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "data")
OUTPUT_FILE = os.path.join(OUTPUT_DIR, "patient_reviews.csv")

HOSPITALS = [
    "City General Hospital", "St. Mary's Medical Center",
    "Riverside Community Hospital", "University Health System",
    "Memorial Regional Hospital", "Lakewood Medical Center",
    "Oakview Healthcare", "Summit Medical Group",
    "Valley Presbyterian Hospital", "Northside Medical Center",
]

DEPARTMENTS = [
    "Emergency", "Cardiology", "Orthopedics", "Pediatrics",
    "Oncology", "Neurology", "Maternity", "General Medicine",
]

# ── Review Templates by Rating ────────────────────────────────────────────
# Each template is a tuple: (text_template, topics_covered)
# {department} and {hospital} are placeholders filled at generation time.

REVIEWS_5_STAR = [
    "Exceptional experience at {hospital}'s {department} department. The doctors and nurses were incredibly attentive. Wait time was minimal and the facility was spotless. I felt truly cared for throughout my entire visit.",
    "I cannot say enough good things about the {department} team at {hospital}. From check-in to discharge, every staff member was professional, compassionate, and thorough. The communication about my treatment plan was excellent.",
    "Outstanding care in {department}! The medical staff at {hospital} went above and beyond. My doctor took the time to explain everything clearly. The billing process was also transparent with no surprise charges.",
    "Best hospital experience I've ever had. The {department} unit at {hospital} is world-class. Clean rooms, friendly nurses, and the food was actually good! They even followed up with a phone call after discharge.",
    "I was nervous about my visit to {department} but the team at {hospital} made me feel completely at ease. The doctor was knowledgeable and patient with all my questions. Highly recommend this hospital.",
    "The {department} department at {hospital} exceeded all my expectations. Short wait times, thorough examination, and the staff treated me with genuine kindness. The facility is modern and well-maintained.",
    "Five stars for {hospital}'s {department} unit! The entire process was smooth from scheduling to treatment. My nurse was phenomenal, checking on me regularly and explaining every medication. Top-notch care.",
    "Amazing experience at {hospital}. The {department} team is truly dedicated to patient well-being. Clean facilities, efficient processes, and compassionate care. I'm grateful for the excellent treatment I received.",
    "I've been to many hospitals but {hospital}'s {department} is by far the best. The level of care, attention to detail, and warmth from the staff is unmatched. They truly prioritize patient comfort.",
    "Wonderful experience in the {department} department. The doctors at {hospital} are highly skilled and the support staff is equally impressive. Everything from parking to discharge was well-organized.",
]

REVIEWS_4_STAR = [
    "Good experience overall at {hospital}'s {department}. The medical care was excellent but I did have to wait about 45 minutes past my appointment time. Staff was friendly and professional once I was seen.",
    "Very satisfied with the {department} care at {hospital}. The doctor was thorough and the nurses were attentive. Only minor issue was the parking situation which was quite crowded. Medical care itself was top-notch.",
    "Had a positive experience in {department} at {hospital}. The treatment was effective and the staff was knowledgeable. The facility could use some updating but the quality of care more than makes up for it.",
    "Good care at {hospital}'s {department} department. My doctor was excellent and took time to answer questions. The check-in process was a bit slow but everything else was smooth. Would recommend.",
    "Mostly positive experience at {hospital}. The {department} team provided quality care. Nurses were wonderful. The only downside was the food quality in the cafeteria. But medical care is what matters and it was great.",
    "Solid experience in {department}. {hospital} has skilled doctors and caring nurses. Wait time was reasonable. The billing department took a while to process my insurance but eventually sorted everything out.",
    "The {department} unit at {hospital} provided great medical care. My doctor was competent and caring. The facility was clean though some of the equipment looked dated. Still, I received excellent treatment overall.",
    "Pleased with my visit to {hospital}'s {department}. Staff was welcoming and professional. The doctor gave a thorough examination. Minor complaint would be the noise level in the waiting area. Otherwise great.",
    "Very good experience at {hospital}. The {department} team was professional and efficient. My only suggestion would be better communication about wait times. The actual medical care was outstanding.",
    "Had a great visit to {department} at {hospital}. The nurses were the real stars - so kind and attentive. The doctor was knowledgeable. Only giving 4 stars because the discharge paperwork took too long.",
]

REVIEWS_3_STAR = [
    "Average experience at {hospital}'s {department}. The doctor was competent but seemed rushed. I waited over an hour past my appointment time. Nurses were friendly though. The facility was clean but nothing special.",
    "Mixed feelings about {hospital}'s {department} department. The medical treatment was adequate but communication could be much better. I had to ask multiple times for updates on my test results.",
    "Okay experience in {department}. The staff at {hospital} was generally nice but the long wait time was frustrating. The doctor eventually gave me good care but I felt like I was just a number.",
    "Decent care at {hospital}'s {department} but there's room for improvement. The billing was confusing and I received a surprise charge weeks later. The actual medical treatment was fine though.",
    "Neither great nor terrible at {hospital}. The {department} doctor was knowledgeable but bedside manner could improve. Wait time was about average. Facility was clean. Just an okay experience overall.",
    "Some good, some bad at {hospital}'s {department}. The nursing staff was excellent but the doctor felt dismissive. The facility needs updating and the waiting room chairs were uncomfortable. Treatment was effective though.",
    "Middle of the road experience in {department}. {hospital} has capable doctors but the process is inefficient. Too much paperwork and waiting. Once I saw the doctor, the consultation was thorough.",
    "Fair experience at {hospital}. The {department} department seemed understaffed which led to long waits. When I finally saw the doctor, the care was good. Parking was also a hassle.",
    "Average visit to {hospital}'s {department}. The medical care was acceptable but nothing exceptional. Staff seemed overworked. The facility was clean but the overall atmosphere felt impersonal.",
    "Three stars for {hospital}'s {department}. Good medical expertise but poor organization. My appointment was delayed significantly and no one communicated the delay. Once seen, the doctor was helpful.",
]

REVIEWS_2_STAR = [
    "Disappointed with my experience at {hospital}'s {department}. Waited over two hours to be seen. When the doctor finally arrived, the consultation felt rushed and dismissive. Billing issues added to the frustration.",
    "Below average experience in {department} at {hospital}. The facility was outdated and not very clean. The nursing staff seemed overwhelmed and I had to repeatedly ask for attention. Not impressed.",
    "Frustrating visit to {hospital}. The {department} department had extremely long wait times and poor communication. The doctor didn't take my concerns seriously. I won't be returning.",
    "Not satisfied with {hospital}'s {department}. The billing department made multiple errors on my account. While the medical care was okay, the administrative nightmare that followed ruined the experience.",
    "Poor experience at {hospital}'s {department} department. The staff seemed disorganized and I was given conflicting information by different nurses. The facility was noisy and the room wasn't properly cleaned.",
    "Underwhelming care at {hospital}. My visit to {department} was plagued by long waits and a doctor who seemed more interested in their phone than my symptoms. The follow-up instructions were vague.",
    "Two stars for {hospital}'s {department}. The waiting area was overcrowded and dirty. When I finally saw a doctor, they spent less than five minutes with me. The whole experience felt impersonal and rushed.",
    "Had a negative experience at {hospital}. The {department} team didn't communicate well and I felt my concerns were minimized. Parking was overpriced and the food was terrible. Medical care was mediocre.",
    "Not great at {hospital}'s {department}. The nurse was kind but the doctor was condescending. I was charged for services I didn't receive and getting a refund has been a nightmare. Wouldn't recommend.",
    "Disappointing visit to {department} at {hospital}. The appointment was delayed by nearly two hours with no explanation. The facility felt run-down and the overall experience was below my expectations.",
]

REVIEWS_1_STAR = [
    "Terrible experience at {hospital}'s {department}. Waited over three hours, staff was rude, and the facility was filthy. The doctor misdiagnosed my condition which led to additional costs and suffering. Never going back.",
    "Worst hospital experience of my life at {hospital}. The {department} department is understaffed and the remaining staff seems to not care. My complaints were ignored and billing has been an absolute disaster.",
    "Avoid {hospital}'s {department} at all costs. Unsanitary conditions, rude staff, and astronomical wait times. The doctor was dismissive and gave a wrong prescription. I had to go to another hospital for proper care.",
    "Horrific experience in {department} at {hospital}. I waited four hours only to be seen for five minutes. The nurse was rough and the doctor barely listened. Then they had the audacity to send me an outrageous bill.",
    "One star is generous for {hospital}'s {department}. The facility is falling apart, the staff is apathetic, and the medical care was negligent. I filed a formal complaint. Do NOT go here.",
    "Absolutely appalling service at {hospital}. My {department} visit was a nightmare from start to finish. Lost paperwork, rude receptionist, dirty rooms, and a doctor who clearly didn't read my file.",
    "The worst healthcare experience imaginable at {hospital}'s {department}. Staff showed zero compassion, wait times were absurd, and they billed my insurance incorrectly THREE times. Complete incompetence.",
    "Dangerous level of negligence at {hospital}'s {department} department. My symptoms were ignored, I was given the wrong medication, and no one followed up. I ended up in another ER the next day. Unacceptable.",
    "Stay far away from {hospital}'s {department}. Overcrowded, understaffed, and uncaring. I watched other patients being treated poorly as well. The billing department is a scam. This hospital needs a complete overhaul.",
    "Zero stars if I could for {hospital}. The {department} unit is a disaster. Staff was hostile, rooms were unsanitary, and I was discharged without proper instructions. My condition worsened because of their negligence.",
]

REVIEW_MAP = {
    5: REVIEWS_5_STAR,
    4: REVIEWS_4_STAR,
    3: REVIEWS_3_STAR,
    2: REVIEWS_2_STAR,
    1: REVIEWS_1_STAR,
}

# Rating distribution weights (realistic: skewed toward positive)
RATING_WEIGHTS = [0.08, 0.12, 0.20, 0.30, 0.30]  # 1-star to 5-star

AGE_RANGES = list(range(18, 86))
GENDERS = ["Male", "Female", "Non-binary", "Prefer not to say"]
GENDER_WEIGHTS = [0.45, 0.47, 0.04, 0.04]


def random_date(start_year=2016, end_year=2020):
    """Generate a random date between start_year and end_year."""
    start = datetime(start_year, 1, 1)
    end = datetime(end_year, 12, 31)
    delta = (end - start).days
    return start + timedelta(days=random.randint(0, delta))


def generate_review(review_id):
    """Generate a single synthetic patient review."""
    rating = random.choices([1, 2, 3, 4, 5], weights=RATING_WEIGHTS, k=1)[0]
    hospital = random.choice(HOSPITALS)
    department = random.choice(DEPARTMENTS)
    template = random.choice(REVIEW_MAP[rating])
    review_text = template.format(hospital=hospital, department=department)
    date = random_date().strftime("%Y-%m-%d")
    age = random.choice(AGE_RANGES)
    gender = random.choices(GENDERS, weights=GENDER_WEIGHTS, k=1)[0]

    return {
        "review_id": review_id,
        "hospital_name": hospital,
        "department": department,
        "review_text": review_text,
        "rating": rating,
        "date": date,
        "reviewer_age": age,
        "gender": gender,
    }


def main():
    """Generate the full synthetic dataset and save to CSV."""
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    reviews = [generate_review(i + 1) for i in range(NUM_REVIEWS)]

    fieldnames = [
        "review_id", "hospital_name", "department",
        "review_text", "rating", "date", "reviewer_age", "gender",
    ]

    with open(OUTPUT_FILE, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(reviews)

    print(f"✅ Generated {NUM_REVIEWS} patient reviews → {OUTPUT_FILE}")
    print(f"   Columns: {', '.join(fieldnames)}")

    # Print rating distribution
    from collections import Counter
    rating_counts = Counter(r["rating"] for r in reviews)
    print(f"   Rating distribution: { {k: rating_counts[k] for k in sorted(rating_counts)} }")


if __name__ == "__main__":
    main()
