"""
src/data_generator.py
Generates a balanced synthetic fake-vs-real news dataset.
Run directly:  python src/data_generator.py
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import random
import pandas as pd
from config.config import (
    RAW_DATA_PATH, DATA_DIR, N_REAL, N_FAKE, RANDOM_SEED
)

random.seed(RANDOM_SEED)

# ── Templates ──────────────────────────────────────────────────────────────
REAL_TEMPLATES = [
    ("Scientists discover {adj} evidence of {topic} in {place}", "science"),
    ("Government announces new {policy} policy affecting {group}", "politics"),
    ("Stock market {direction} as {company} reports {adj} quarterly earnings", "finance"),
    ("{country} signs {type} agreement with {country2} on {topic}", "world"),
    ("Researchers publish study linking {thing} to {outcome}", "health"),
    ("City council approves {adj} budget for {project} infrastructure", "local"),
    ("{company} launches {adj} product amid growing competition", "tech"),
    ("Health officials confirm {adj} rise in {disease} cases", "health"),
    ("New law requires {group} to {action} by {year}", "politics"),
    ("Olympic athletes from {country} win {medal} medals at world championship", "sports"),
    ("Central bank raises interest rates to combat {adj} inflation", "finance"),
    ("Local schools adopt {adj} curriculum changes for next academic year", "education"),
    ("Climate scientists warn of {adj} sea level rise by 2050", "science"),
    ("Tech giant {company} faces antitrust investigation in {place}", "tech"),
    ("Survey shows {pct}% of voters support {policy} reform", "politics"),
]

FAKE_TEMPLATES = [
    ("SHOCKING: {celebrity} secretly {action} with {group}!", "celebrity"),
    ("BREAKING: Government hiding truth about {topic} — leaked documents reveal", "conspiracy"),
    ("Doctors HATE this: {thing} cures {disease} in just {days} days!", "health_scam"),
    ("Scientists SILENCED after discovering {topic} causes {bad_thing}", "conspiracy"),
    ("EXCLUSIVE: {celebrity} caught {action} — insider reveals ALL", "celebrity"),
    ("The {group} are controlling {topic} and nobody is talking about it!", "conspiracy"),
    ("This simple {thing} trick will make you {outcome} overnight!", "clickbait"),
    ("LEAKED: {company} has been {action} your data for years", "tech_fear"),
    ("ALERT: New {thing} is secretly {bad_thing} — share before deleted!", "viral"),
    ("You won't BELIEVE what {celebrity} said about {topic}!", "clickbait"),
    ("Mainstream media REFUSES to cover {topic} crisis — here's the truth", "conspiracy"),
    ("MIRACLE: Man cures {disease} using only {thing} — Big Pharma furious", "health_scam"),
    ("PROOF: {event} was staged by {group} — {pct}% of experts agree", "conspiracy"),
    ("{country} secretly planning {bad_thing} — whistleblower exposes plot", "geopolitical"),
    ("WARNING: {thing} in your home is {bad_thing} your family!", "fear"),
]

FILL = {
    "adj":       ["significant","alarming","unprecedented","surprising","major","critical","historic","notable","dramatic","new"],
    "topic":     ["climate change","quantum computing","artificial intelligence","clean energy","biodiversity","inflation","cybersecurity","public health","space exploration","nuclear energy"],
    "place":     ["Antarctica","the Arctic","Silicon Valley","Europe","Southeast Asia","South America","the Pacific","the Himalayas","sub-Saharan Africa","Central Asia"],
    "policy":    ["tax reform","housing","immigration","healthcare","education","environmental","trade","defense","digital privacy","agricultural"],
    "group":     ["small businesses","teachers","farmers","seniors","veterans","students","workers","immigrants","researchers","local governments"],
    "direction": ["rises","falls","fluctuates","surges","drops","stabilizes","rebounds","dips"],
    "company":   ["TechCore","NovaSoft","GlobalNet","DataStream","FutureWorks","InnovateCo","QuantumTech","MetaSphere"],
    "country":   ["Germany","Brazil","India","Japan","Canada","Australia","South Korea","France","Mexico","Nigeria"],
    "country2":  ["China","the US","UK","Russia","UAE","Singapore","Israel","Turkey","Saudi Arabia","Argentina"],
    "type":      ["bilateral trade","climate","security","cultural exchange","research","digital commerce","health","defense"],
    "thing":     ["coffee","exercise","sleep","a common herb","this mineral","vitamin D","cold water","meditation","a household spice","red wine"],
    "outcome":   ["lose weight","cure cancer","boost IQ","live longer","improve memory","build wealth","reverse aging","heal arthritis"],
    "project":   ["road","bridge","school","hospital","transit","water","energy","park","technology","housing"],
    "disease":   ["diabetes","arthritis","depression","cancer","Alzheimer's","hypertension","chronic fatigue","autism","heart disease","migraines"],
    "medal":     ["gold","silver","bronze","multiple"],
    "pct":       [str(x) for x in range(51, 97)],
    "year":      ["2025","2026","2027","2028","2030"],
    "celebrity": ["A top politician","A famous CEO","A Hollywood star","A sports icon","A music legend","A tech billionaire"],
    "action":    ["meeting","colluding","hiding","faking","manipulating","staging","secretly funding","bribing"],
    "bad_thing": ["poisoning","spying on","controlling","destroying","harming","secretly tracking","brainwashing"],
    "days":      ["3","7","10","14","21"],
    "event":     ["The election","The pandemic","The market crash","The protest","The disaster","The incident"],
}

REAL_BODIES = [
    "According to officials, the announcement follows months of careful review and analysis by independent experts.",
    "The study, published in a peer-reviewed journal, involved over 10,000 participants across multiple countries.",
    "Data from multiple credible sources confirm the trend, though experts urge continued monitoring.",
    "Authorities emphasized that proper protocols were followed throughout the process.",
    "Independent analysts have verified the claims using publicly available information and official records.",
    "The development comes after years of collaborative research involving institutions from several nations.",
    "Critics argue the measures do not go far enough, while supporters say they represent meaningful progress.",
    "Official statements released today confirm the details, with documentation available on government portals.",
    "The findings, while preliminary, are consistent with earlier research and have undergone peer review.",
    "Economists caution that multiple factors contributed to the outcome, and single-cause explanations are too simplistic.",
]

FAKE_BODIES = [
    "Sources close to the situation, who cannot be named for their own safety, confirm what mainstream media refuses to say.",
    "The evidence is being suppressed by powerful elites — but brave insiders have risked everything to get this out.",
    "Studies funded by independent researchers (not Big Pharma!) prove what they don't want you to know.",
    "Share this before it gets taken down! They are actively censoring this information right now.",
    "Thousands of people have already tried this and the results are UNDENIABLE. The establishment is terrified.",
    "A whistleblower leaked documents proving this has been going on for decades — and nobody will talk about it.",
    "Do your own research! The truth is hiding in plain sight once you connect the dots.",
    "This 'coincidence' is statistically impossible. Wake up and see what they're hiding from you.",
    "Mainstream media blackout confirmed. This is the story they NEVER want you to see.",
    "The globalists are panicking because people are finally waking up to the truth.",
]


def _fill(template: str) -> str:
    result = template
    for key, values in FILL.items():
        placeholder = "{" + key + "}"
        while placeholder in result:
            result = result.replace(placeholder, random.choice(values), 1)
    return result


def generate(n_real: int = N_REAL, n_fake: int = N_FAKE, save: bool = True) -> pd.DataFrame:
    rows = []

    for _ in range(n_real):
        tmpl, cat = random.choice(REAL_TEMPLATES)
        title = _fill(tmpl)
        body  = random.choice(REAL_BODIES) + " " + random.choice(REAL_BODIES)
        rows.append({
            "title":            title,
            "text":             body,
            "label":            "REAL",
            "category":         cat,
            "credibility_score": round(random.uniform(0.70, 0.99), 2),
            "source_type":      random.choice(["newspaper","news_agency","government","academic","broadcaster"]),
        })

    for _ in range(n_fake):
        tmpl, cat = random.choice(FAKE_TEMPLATES)
        title = _fill(tmpl)
        body  = random.choice(FAKE_BODIES) + " " + random.choice(FAKE_BODIES)
        rows.append({
            "title":            title,
            "text":             body,
            "label":            "FAKE",
            "category":         cat,
            "credibility_score": round(random.uniform(0.01, 0.35), 2),
            "source_type":      random.choice(["blog","social_media","satire_site","unknown","tabloid"]),
        })

    random.shuffle(rows)
    df = pd.DataFrame(rows)
    df.index.name = "id"

    if save:
        os.makedirs(DATA_DIR, exist_ok=True)
        df.to_csv(RAW_DATA_PATH)
        print(f"[data_generator] Saved {len(df)} rows → {RAW_DATA_PATH}")
        print(df["label"].value_counts().to_string())

    return df


if __name__ == "__main__":
    generate()
