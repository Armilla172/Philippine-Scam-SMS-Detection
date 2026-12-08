
import pandas as pd
import random
from pathlib import Path

# ==========================================
# SYNTHETIC LEGITIMATE SMS DATASET
# Target: 100 messages
# Label: 0 = Legitimate
# ==========================================

random.seed(42)

# 10 greeting styles
greetings = [
    "Hi",
    "Hello",
    "Good morning",
    "Good afternoon",
    "Good evening",
    "Kumusta",
    "Magandang umaga",
    "Maayong buntag",
    "Uy",
    "Hello po"
]

# 10 categories with 10 different messages each
categories = {
    "School": [
        "our class starts at 8 AM tomorrow",
        "please bring your notebook to school",
        "the teacher moved our meeting to Friday",
        "I finished our assignment already",
        "see you at the library after class",
        "our examination is scheduled next week",
        "the classroom is open now",
        "I will send you my notes later",
        "our group presentation is on Monday",
        "the school activity starts this afternoon"
    ],

    "Friends": [
        "are you free to meet later",
        "see you at the canteen",
        "thank you for helping me yesterday",
        "let us watch a movie this weekend",
        "I am already on my way",
        "message me when you arrive",
        "that was a fun day with everyone",
        "let us meet after our class",
        "I will see you tomorrow",
        "hope you have a wonderful day"
    ],

    "Family": [
        "Mom said dinner is ready",
        "Dad will arrive home this evening",
        "please tell everyone I am on my way",
        "we are visiting Grandma this Sunday",
        "I will help prepare lunch today",
        "your brother is already at home",
        "we will have a family gathering tomorrow",
        "please remember to bring your jacket",
        "everyone is waiting for you",
        "thank you for calling earlier"
    ],

    "Work": [
        "our team meeting starts at 9 AM",
        "I have finished the report",
        "please review the document tomorrow",
        "the office will open at 8 AM",
        "I will attend the meeting this afternoon",
        "the project discussion is moved to Friday",
        "thank you for your cooperation",
        "the updated schedule is ready",
        "I will be at the office tomorrow",
        "our presentation went well today"
    ],

    "Food": [
        "lunch is ready at the dining table",
        "what would you like to eat today",
        "I am cooking dinner right now",
        "let us buy food after work",
        "the grocery store is open today",
        "I bought bread for breakfast",
        "we are having snacks this afternoon",
        "please save some food for me",
        "I will prepare coffee for everyone",
        "let us eat together later"
    ],

    "Appointments": [
        "your appointment is scheduled for Monday",
        "the meeting is confirmed for tomorrow",
        "I will arrive ten minutes early",
        "our consultation starts at 2 PM",
        "the schedule has been updated",
        "please let me know if you are available",
        "we can meet next Wednesday",
        "the reservation is confirmed",
        "I will call you after the appointment",
        "thank you for confirming our schedule"
    ],

    "Hobbies": [
        "I started reading a new book",
        "let us play basketball this afternoon",
        "I enjoy listening to music",
        "the photography club meets on Saturday",
        "I finished watching the movie",
        "we can practice dancing tomorrow",
        "I will bring my guitar later",
        "the game was exciting yesterday",
        "I joined the school art activity",
        "let us go jogging this weekend"
    ],

    "Community": [
        "the neighborhood meeting starts at 4 PM",
        "our community activity is on Saturday",
        "the clean up drive begins tomorrow",
        "please attend the barangay meeting",
        "the basketball game starts this afternoon",
        "the community center is open today",
        "we will organize the event next week",
        "thank you for joining our activity",
        "the volunteers will meet at the hall",
        "the program starts after lunch"
    ],

    "Travel": [
        "I arrived safely at the bus terminal",
        "we are leaving early tomorrow morning",
        "the bus will arrive at 10 AM",
        "I am already at the meeting place",
        "the trip was comfortable",
        "we will visit the beach this Sunday",
        "I will be home before dinner",
        "the weather is nice for traveling today",
        "please tell me when you arrive",
        "we are preparing for our weekend trip"
    ],

    "Filipino and Taglish": [
        "Nasa bahay na ako",
        "Kumain ka na ba ng lunch",
        "Mamaya na lang tayo magkita",
        "Salamat sa tulong mo kahapon",
        "Papunta na ako sa school",
        "May klase tayo bukas ng umaga",
        "Tapos na ako sa assignment natin",
        "Ingat ka sa pag-uwi mamaya",
        "Magkita tayo pagkatapos ng klase",
        "Okay lang, see you tomorrow"
    ]
}

# Generate 100 unique messages (10 categories x 10 distinct sentences)
messages = []

for category, sentences in categories.items():
    for idx, sentence in enumerate(sentences):
        greeting = greetings[idx % len(greetings)]
        messages.append(f"{greeting}, {sentence}")

# Shuffle messages
random.shuffle(messages)

# Check dataset
assert len(messages) == 100
assert len(set(messages)) == 100

# Create DataFrame
df = pd.DataFrame({
    "text": messages,
    "label": 0
})

# Define folders
synthetic_folder = Path("data/synthetic")
docs_folder = Path("docs")

synthetic_folder.mkdir(parents=True, exist_ok=True)
docs_folder.mkdir(parents=True, exist_ok=True)

# Save CSV
df.to_csv(
    synthetic_folder / "LEGIT_SMS.csv",
    index=False,
    encoding="utf-8-sig"
)

# Save documentation
documentation = """
SYNTHETIC LEGITIMATE SMS DATASET

Project: Philippine Scam SMS Detection System

Source: ChatGPT-assisted synthetic generation
Total records: 100
Label: 0 = Legitimate

Languages:
- English
- Filipino
- Taglish

Categories:
- School
- Friends
- Family
- Work
- Food
- Appointments
- Hobbies
- Community
- Travel
- Filipino and Taglish

IMPORTANT:
These messages are artificially generated examples.
They are not actual collected SMS messages.

The dataset is intended for academic training experiments.
Synthetic data may not represent real-world SMS behavior.
Model performance should be evaluated separately using
unseen, independently collected messages.
"""

(docs_folder / "SYNTHETIC_DATA_DOCUMENTATION.txt").write_text(
    documentation.strip(),
    encoding="utf-8"
)

# Display results
print("======================================")
print("DATASET GENERATION SUCCESSFUL!")
print("======================================")
print("Total messages:", len(df))
print("Unique messages:", df["text"].nunique())
print("Legitimate labels:", (df["label"] == 0).sum())
print("Categories:", len(categories))

print("\nSaved files:")
print("data/synthetic/LEGIT_SMS.csv")
print("docs/SYNTHETIC_DATA_DOCUMENTATION.txt")

print("\nFirst 5 messages:")
print(df.head().to_string(index=False))
