#!/usr/bin/env python3
"""Build data/phrases.json: 50 calibration sentences (your Recording_Instructions document) + a 500-phrase bank.

Half of the bank is "aligned" (single words, digits, command words, radio
alphabet and short command phrases, the vocabulary style of TORGO / UA-Speech).
Half is "everyday" (your 50 sentences plus new everyday sentences).

If you pass --manifest manifests/train.jsonl, the aligned half is drawn from
the REAL texts of TORGO / UA-Speech rows in your manifest instead of the
generated vocabulary, so it matches your data exactly.
"""
import argparse, itertools, json, os, random, re

HERE = os.path.dirname(os.path.abspath(__file__))
rng = random.Random(7)

DIGITS = "zero one two three four five six seven eight nine".split()
COMMANDS = "yes no up down left right forward back select menu".split()
RADIO = ("alpha bravo charlie delta echo foxtrot golf hotel india juliet kilo lima mike "
         "november oscar papa quebec romeo sierra tango uniform victor whiskey x-ray yankee zulu").split()
COMPUTER = "command delete enter escape help insert return shift space tab backspace cancel copy paste save open close".split()
COMMON = ("the of and to in is you that it he was for on are as with his they at be this from have or by one had "
          "not but what all were when we there can an your which their said if do will each about how up out them "
          "then she many some so these would other into has more her two like him see time could no make than first "
          "been its who now people my made over did down only way find use may water long little very after words "
          "called just where most know get through back much before go good new write our used me man too any day same "
          "right look think also around another came come work three word must because does part even place well such "
          "here take why things help put years different away again off went old number great tell men say small every "
          "found still between name should home big give air line set own under read last never us left end along while "
          "might next sound below saw something thought both few those always looked show large often together asked "
          "house don't world going want school important until form food keep children feet land side without boy once "
          "animals life enough took sometimes four head above kind began almost live page got earth need far hand high "
          "year mother light country father let night picture being study second soon story since white ever paper hard "
          "near sentence better best across during today however sure knew it's try told young sun thing whole hear "
          "example heard several change answer room sea against top turned learn point city play toward five using "
          "himself usually").split()

# Your 50 sentences (same order as the recordings).
SENT50 = open(os.path.join(HERE, "data", "sentences50.txt")).read().strip().split("\n") if os.path.exists(os.path.join(HERE, "data", "sentences50.txt")) else []

def clean(t):
    t = t.lower().replace("-", " ")
    return re.sub(r"\s+", " ", re.sub(r"[^a-z' ]", "", t)).strip()

def aligned_generated():
    out = []
    def add(t, kind): out.append((t, kind))
    for w in DIGITS: add(w, "digit")
    for w in COMMANDS: add(w, "command")
    for w in RADIO: add(w, "radio")
    for w in COMPUTER: add(w, "computer command")
    for w in COMMON[:120]: add(w, "common word")
    # digit sequences (2-4 digits)
    for n in (2, 3, 4):
        seen = set()
        while len(seen) < (14 if n == 2 else 12 if n == 3 else 8):
            seen.add(" ".join(rng.choice(DIGITS) for _ in range(n)))
        for s in sorted(seen): add(s, "digit sequence")
    # command + target
    for c in ("select", "go", "move", "press", "choose", "say"):
        for t in rng.sample(DIGITS + RADIO[:10] + COMMANDS, 6):
            add(f"{c} {t}", "command phrase")
    # radio alphabet pairs
    for _ in range(14):
        a, b = rng.sample(RADIO, 2); add(f"{a} {b}", "radio pair")
    # short common-word phrases
    for _ in range(30):
        add(" ".join(rng.sample(COMMON[:60], rng.choice((2, 3)))), "common phrase")
    return out

def aligned_from_manifest(path, n):
    rows = []
    seen = set()
    for line in open(path):
        r = json.loads(line)
        if r.get("source") in ("torgo", "uaspeech", "ua-speech", "ua_speech"):
            t = clean(r["text"])
            if t and t not in seen and len(t.split()) <= 12:
                seen.add(t); rows.append((t, r["source"]))
    rng.shuffle(rows)
    return rows[:n]

SUBJ = ["I", "Please", "Can you", "Could you", "I need you to", "I would like you to", "Would you"]
THINGS = ["the window", "the door", "the light", "the television", "the radio", "my phone", "my glasses", "my tablet",
          "the blanket", "my chair", "the lamp", "the fan", "the heater", "my water", "the remote", "my charger"]
def everyday_generated():
    out = []
    A = [("Please {v} {t}.", 1)]
    verbs = ["bring me", "give me", "move", "turn off", "turn on", "close", "open", "pass me", "find", "check"]
    for v in verbs:
        for t in rng.sample(THINGS, 4):
            out.append(f"Please {v} {t}.")
    feelings = ["tired", "hungry", "thirsty", "cold", "warm", "comfortable", "a little dizzy", "ready to go", "worried", "better today"]
    for f in feelings:
        out += [f"I feel {f} right now.", f"Am I {f.split()[-1] if ' ' in f else f}?"][:1]
    food = ["a cup of tea", "some toast", "a glass of juice", "a bowl of soup", "an apple", "a sandwich", "some rice", "a banana", "scrambled eggs", "a slice of cake"]
    for f in food:
        out += [f"I would like {f} for lunch.", f"Could I have {f}, please?"]
    people = ["my sister", "my brother", "my mother", "my father", "my friend", "the doctor", "the neighbor", "my teacher", "my daughter", "my son", "my aunt", "my coach"]
    acts = ["call", "text", "send a message to", "ask", "visit", "wave to", "write a note for", "invite"]
    for p in people:
        for a in rng.sample(acts, 2):
            out.append(f"Please {a} {p} this afternoon.")
    times = ["at noon", "after dinner", "on Monday morning", "before the weekend", "at half past four", "tomorrow evening", "later today", "next Thursday", "at a quarter to six", "in the morning"]
    events = ["The appointment is", "Dinner is", "The class starts", "The package arrives", "The bus comes", "The movie begins", "The visit is", "My shift ends"]
    for e in events:
        for t in rng.sample(times, 4):
            out.append(f"{e} {t}.")
    weather = ["sunny", "cloudy", "windy", "rainy", "foggy", "snowy", "very hot", "quite chilly"]
    for w in weather:
        out += [f"It is {w} outside today.", f"Will it be {w} this weekend?"]
    qs = ["What time is it?", "Where did I leave my keys?", "Is anyone home?", "How was your day?", "What is for dinner tonight?",
          "Did the mail come yet?", "Can we go outside for a while?", "Who is at the door?", "When is the next appointment?",
          "Is the water warm enough?", "Do we have any milk left?", "Which channel is the game on?", "May I use the computer now?",
          "Are the lights still on?", "How long will it take?"]
    out += qs
    misc = ["Thank you very much for your help.", "Good morning, I hope you slept well.", "Please speak a little more slowly.",
            "I did not hear that, could you say it again?", "Yes, that is exactly what I meant.", "No, that is not what I said.",
            "Let us take a short break and rest.", "I enjoy listening to music in the evening.", "The garden looks lovely this spring.",
            "Please read me the next page.", "Turn the volume down a little.", "Turn the volume up a little.",
            "I will be ready in five minutes.", "Please keep the door open.", "The coffee is too hot to drink.",
            "My favorite show starts at eight.", "We should water the plants today.", "Please set an alarm for seven.",
            "Remind me to take my pills at noon.", "I would like to go for a walk.", "Help me sit up a little higher.",
            "Please play my favorite song.", "What is the date today?", "Please write that down for me.",
            "Read the last message out loud.", "I am going to rest my voice now."]
    out += misc
    places = ["the kitchen", "the garden", "the living room", "the bathroom", "the bedroom", "the porch", "the library", "the pharmacy", "the park", "the grocery store"]
    plans = ["I want to go to {p} after lunch.", "Please take me to {p} now.", "Is anyone waiting in {p}?", "Someone left a bag in {p}."]
    for p_ in places:
        for t in rng.sample(plans, 3):
            out.append(t.format(p=p_))
    items = ["my glasses", "the remote", "my phone", "my charger", "the blue blanket", "my wallet", "the newspaper", "my slippers", "my keys", "the spoon", "my hat", "the cushion"]
    for i_ in items:
        out += [f"I cannot find {i_} anywhere.", f"Please put {i_} where I can reach it."]
    days = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    for d_ in days:
        out += [f"I have an appointment on {d_} afternoon.", f"Please remind me about the visit on {d_}."]
    hobbies = ["read a book", "listen to the radio", "watch a movie", "play a card game", "do a crossword", "paint a picture", "sing a song", "bake some bread"]
    for h in hobbies:
        out += [f"I would love to {h} this evening.", f"Let us {h} together later."]
    return out

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", help="your manifests/train.jsonl; aligned half is taken from its TORGO/UA rows")
    ap.add_argument("--out", default=os.path.join(HERE, "data", "phrases.json"))
    ap.add_argument("--size", type=int, default=500)
    a = ap.parse_args()
    half = a.size // 2

    # --- everyday half
    ev = []
    gen = [clean(t) for t in everyday_generated()]
    seen = {clean(s) for s in SENT50}   # the bank never repeats a calibration sentence
    for g, raw in zip(gen, everyday_generated()):
        if g and g not in seen and len(g.split()) >= 3:
            seen.add(g); ev.append((raw, "everyday"))
    rng.shuffle(ev)
    ev = ev[:half]
    assert len(ev) == half, f"only {len(ev)} everyday phrases, need {half}"

    # --- aligned half
    if a.manifest:
        al = aligned_from_manifest(a.manifest, half)
        src = "manifest"
    else:
        al, seen_a = [], set()
        for t, k in aligned_generated():
            if clean(t) not in seen_a:
                seen_a.add(clean(t)); al.append((t, k))
        src = "generated vocabulary"
    # keep a balanced mix of kinds when over-full
    by = {}
    for t, k in al: by.setdefault(k, []).append((t, k))
    mixed = []
    for grp in itertools.zip_longest(*by.values()):
        mixed += [x for x in grp if x]
    al = mixed[:half]

    bank = []
    for t, k in al: bank.append({"text": t, "group": "aligned", "kind": k})
    for t, k in ev: bank.append({"text": t, "group": "everyday", "kind": k})
    # interleave aligned and everyday so any prefix is ~50/50
    A_ = [b for b in bank if b["group"] == "aligned"]; E_ = [b for b in bank if b["group"] == "everyday"]
    inter = [x for pair in itertools.zip_longest(A_, E_) for x in pair if x]
    for i, b in enumerate(inter, 1): b["id"] = f"p{i:04d}"

    cats = [(18, "General / phonetically varied"), (30, "Study / research"), (35, "Communication repair"),
            (39, "Care / positioning"), (46, "Medical / equipment"), (50, "Environment / devices")]
    def cat(n):
        return next(c for last, c in cats if n <= last)
    assert len(SENT50) == 50, "data/sentences50.txt must hold the 50 document sentences"
    calib = [{"text": t, "group": "calibration", "kind": cat(i)} for i, t in enumerate(SENT50, 1)]
    for i, c in enumerate(calib, 1): c["id"] = f"c{i:02d}"

    json.dump({"version": 1, "aligned_source": src, "calibration": calib, "bank": inter},
              open(a.out, "w"), indent=1)
    print(f"calibration={len(calib)} bank={len(inter)} aligned={len(A_)} everyday={len(E_)} (aligned from {src}) -> {a.out}")

if __name__ == "__main__":
    main()
