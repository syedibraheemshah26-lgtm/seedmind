#!/usr/bin/env python3
"""Build a large plain-English primer for the speaking region.

The seed learns to talk from what it reads. This script writes two files:

  data/corpus/worldbook.txt  one question/answer pair per line
  data/corpus/stories.txt    short declarative paragraphs

Nothing here is copied from the unseen probes. The script refuses to write a
file if any probe line appears in it. Run it from the repo root:

    python3 scripts/make_corpus.py
"""
from __future__ import annotations

import random
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CORPUS = ROOT / "data" / "corpus"
PROBES = ROOT / "data" / "probes" / "unseen.txt"

# ---------------------------------------------------------------- word banks
ANIMALS = ["dog", "horse", "cow", "sheep", "pig", "goat", "duck", "rabbit", "mouse",
           "lion", "tiger", "bear", "wolf", "fox", "deer", "frog", "fish", "bee", "ant",
           "butterfly", "elephant", "monkey", "snake", "turtle", "whale", "owl", "eagle"]
FOODS = ["bread", "cheese", "butter", "rice", "soup", "pasta", "potato", "carrot", "onion",
         "tomato", "bean", "pea", "corn", "oat", "honey", "sugar", "salt", "pepper", "egg",
         "milk", "juice", "tea", "coffee", "cake", "cookie", "pie", "salad", "sandwich"]
DRINKS = ["water", "milk", "juice", "tea", "coffee", "soup"]
PLACES = ["home", "school", "library", "shop", "market", "park", "garden", "farm", "city",
          "village", "road", "bridge", "river", "forest", "mountain", "beach", "island",
          "kitchen", "bedroom", "office", "station", "harbour", "field", "valley"]
OBJECTS = ["chair", "table", "bed", "lamp", "book", "pen", "pencil", "paper", "bag", "box",
           "bottle", "cup", "plate", "spoon", "fork", "knife", "key", "ring", "hat", "coat",
           "shoe", "shirt", "blanket", "pillow", "towel", "brush", "comb", "mirror", "clock",
           "bell", "rope", "ladder", "bucket", "basket", "hammer", "nail", "saw", "needle"]
NATURE = ["sun", "cloud", "rain", "snow", "wind", "storm", "river", "lake", "sea", "wave",
          "sand", "stone", "soil", "grass", "leaf", "tree", "flower", "seed", "root",
          "branch", "hill", "valley", "field", "forest", "shadow", "light", "fire", "smoke"]
ACTIONS = ["walk", "run", "jump", "swim", "sit", "stand", "sleep", "wake", "eat", "drink",
           "cook", "clean", "wash", "read", "write", "talk", "listen", "think", "learn",
           "teach", "help", "give", "take", "make", "build", "break", "fix", "open", "close",
           "start", "stop", "wait", "come", "go", "see", "hear", "smell", "taste", "touch",
           "carry", "push", "pull", "throw", "catch", "hold", "drop", "find", "keep", "share",
           "ask", "answer", "call", "count", "measure", "choose", "plan", "try", "win", "grow"]
FEELINGS = ["happy", "sad", "calm", "tired", "hungry", "thirsty", "cold", "warm", "afraid",
            "brave", "curious", "proud", "shy", "angry", "quiet", "glad", "lonely", "safe"]
ADJECTIVES = ["small", "large", "soft", "hard", "warm", "cold", "bright", "dark", "quiet",
              "loud", "clean", "dirty", "heavy", "light", "fast", "slow", "old", "new",
              "good", "sweet", "sharp", "round", "long", "short", "deep", "high"]
PEOPLE = ["the child", "the girl", "the boy", "the teacher", "the farmer", "my friend",
          "the old man", "the woman", "the man", "the baker", "the doctor",
          "a young student", "the mother", "the father", "the neighbour"]
PEOPLE_ADJ = ["kind", "quiet", "old", "young", "brave", "gentle", "happy", "clever",
              "calm", "tired", "patient", "friendly"]

# ------------------------------------------------------------------- facts
# (subject with article, one plain definition). No probe subject is listed.
FACTS = [
    ("a dog", "a dog is a friendly animal that people keep as a pet."),
    ("a horse", "a horse is a large strong animal that people ride."),
    ("a cow", "a cow is a farm animal that gives milk."),
    ("a sheep", "a sheep is a farm animal with a thick wool coat."),
    ("a fish", "a fish is an animal that lives in water and swims."),
    ("a tree", "a tree is a tall plant with a trunk and branches."),
    ("a flower", "a flower is the bright part of a plant that makes seeds."),
    ("a book", "a book is a set of pages with words that you read."),
    ("a pen", "a pen is a small tool that puts ink on paper."),
    ("a table", "a table is a flat board with legs that holds things."),
    ("a chair", "a chair is a seat for one person with a back."),
    ("a bed", "a bed is a soft place where a person sleeps."),
    ("a house", "a house is a building where people live."),
    ("a school", "a school is a place where children go to learn."),
    ("a library", "a library is a place full of books that people read."),
    ("a garden", "a garden is a piece of land where plants grow."),
    ("a river", "a river is a long stream of water that flows to the sea."),
    ("a mountain", "a mountain is a very high hill of rock and earth."),
    ("a road", "a road is a hard path that cars and people travel on."),
    ("a bridge", "a bridge is a structure that carries a road over water."),
    ("water", "water is a clear liquid that people and plants need to live."),
    ("bread", "bread is a food made from flour and baked in an oven."),
    ("milk", "milk is a white drink that comes from a cow."),
    ("rice", "rice is a small white grain that people cook and eat."),
    ("soup", "soup is a warm liquid food made from meat or plants."),
    ("a cup", "a cup is a small container that you drink from."),
    ("a spoon", "a spoon is a small tool with a round end for eating."),
    ("a knife", "a knife is a sharp tool that cuts things."),
    ("a box", "a box is a container with flat sides that holds things."),
    ("a bag", "a bag is a soft container with handles that carries things."),
    ("a key", "a key is a small metal tool that opens a lock."),
    ("a lamp", "a lamp is a device that makes light in a room."),
    ("a mirror", "a mirror is a smooth glass that shows your face."),
    ("a hat", "a hat is a cover that you wear on your head."),
    ("a coat", "a coat is a warm piece of clothing for the outside."),
    ("a shoe", "a shoe is a cover for your foot."),
    ("a blanket", "a blanket is a warm cover for a bed."),
    ("a pillow", "a pillow is a soft bag that rests under your head."),
    ("the sun", "the sun is the bright star that gives the earth light and heat."),
    ("rain", "rain is water that falls from the clouds."),
    ("snow", "snow is soft white ice that falls from the sky in cold weather."),
    ("wind", "wind is air that moves across the land."),
    ("a cloud", "a cloud is a soft mass of water drops high in the sky."),
    ("a river bank", "a river bank is the side of a river where the land meets the water."),
    ("a road sign", "a road sign is a board beside a road that tells you where to go."),
    ("a friend", "a friend is a person who likes you and helps you."),
    ("a family", "a family is a group of people who live together and care for each other."),
    ("a teacher", "a teacher is a person who helps others learn."),
    ("a doctor", "a doctor is a person who helps sick people get well."),
    ("a farmer", "a farmer is a person who grows plants and keeps animals."),
    ("a baker", "a baker is a person who bakes bread and cakes."),
    ("a letter", "a letter is a mark that stands for a sound in writing."),
    ("a word", "a word is a small group of letters with a meaning."),
    ("a sentence", "a sentence is a group of words that says something complete."),
    ("a story", "a story is a tale about people or events."),
    ("a language", "a language is a set of words that people use to talk."),
    ("a number", "a number is a word or mark that tells how many."),
    ("time", "time is what passes while things change."),
    ("a day", "a day is the time from one morning to the next."),
    ("a morning", "a morning is the early part of the day after you wake."),
    ("an evening", "an evening is the end of the day before night."),
    ("a season", "a season is one of the four parts of the year."),
    ("spring", "spring is the season when plants start to grow."),
    ("summer", "summer is the warm season of the year."),
    ("autumn", "autumn is the season when leaves fall from the trees."),
    ("winter", "winter is the cold season when snow may fall."),
    ("a year", "a year is a period of twelve months."),
    ("a week", "a week is a period of seven days."),
    ("an hour", "an hour is a period of sixty minutes."),
    ("a minute", "a minute is a period of sixty seconds."),
    ("a picture", "a picture is a drawing or photo that shows a thing or a scene."),
    ("music", "music is a pattern of sounds that people enjoy."),
    ("a drum", "a drum is a round instrument that you hit to make a beat."),
    ("a dance", "a dance is a set of movements that follow music."),
    ("a dream", "a dream is the pictures and feelings in your mind while you sleep."),
    ("a hope", "a hope is a wish that something good will happen."),
    ("love", "love is the warm care that you feel for someone."),
    ("joy", "joy is a strong happy feeling."),
    ("fear", "fear is the feeling you get when you think something bad may happen."),
    ("sleep", "sleep is the rest of the body and mind at night."),
    ("work", "work is the effort you make to do a task."),
    ("play", "play is what you do for fun."),
    ("a mistake", "a mistake is something that is not right."),
    ("a question", "a question is a sentence that asks for an answer."),
    ("an answer", "an answer is what you say to a question."),
    ("a rule", "a rule is a guide that tells you what is allowed."),
    ("a promise", "a promise is a statement that you will do something."),
    ("a plan", "a plan is a set of steps to reach a goal."),
    ("a goal", "a goal is something that you want to reach."),
    ("a game", "a game is an activity with rules that people play for fun."),
    ("a toy", "a toy is a small thing that children play with."),
    ("a song", "a song is a short piece of music with words."),
    ("a window", "a window is an opening in a wall that lets in light."),
    ("a door", "a door is a flat panel that opens to let you in or out."),
    ("a wall", "a wall is a flat side of a room or a building."),
    ("a roof", "a roof is the top cover of a building that keeps rain out."),
    ("a floor", "a floor is the bottom surface of a room that you walk on."),
    ("a kitchen", "a kitchen is a room where food is cooked."),
    ("a garden path", "a garden path is a narrow walk between plants."),
    ("a bicycle", "a bicycle is a light vehicle with two wheels that you pedal."),
    ("a car", "a car is a vehicle with four wheels and an engine."),
    ("a train", "a train is a long vehicle that runs on rails."),
    ("a boat", "a boat is a small vehicle that travels on water."),
    ("a plane", "a plane is a vehicle with wings that flies in the air."),
    ("a clock", "a clock is a device that shows the time of day."),
    ("a bell", "a bell is a metal object that rings when it is hit."),
    ("a glass", "a glass is a clear container that you drink from."),
    ("a plate", "a plate is a flat dish that holds food."),
    ("a bottle", "a bottle is a tall container with a neck for liquid."),
    ("a basket", "a basket is a container woven from thin sticks."),
    ("a ladder", "a ladder is a set of steps that helps you climb."),
    ("a rope", "a rope is a thick cord made of twisted fibres."),
    ("a hammer", "a hammer is a tool with a heavy head that drives nails."),
    ("a needle", "a needle is a thin sharp tool that pulls thread."),
    ("a blanket of snow", "a blanket of snow is a soft cover of snow on the ground."),
    ("a seed", "a seed is a small part of a plant that grows into a new plant."),
    ("a leaf", "a leaf is the flat green part of a plant."),
    ("a root", "a root is the part of a plant that holds it in the soil."),
    ("a branch", "a branch is a part of a tree that grows out from the trunk."),
    ("a stone", "a stone is a hard piece of rock."),
    ("sand", "sand is a soft mix of tiny stones on a beach or in a desert."),
    ("soil", "soil is the soft earth that plants grow in."),
    ("a shadow", "a shadow is a dark shape made when a thing blocks light."),
    ("light", "light is what lets your eyes see."),
    ("fire", "fire is the hot bright flame that burns wood."),
    ("smoke", "smoke is the grey cloud that rises from a fire."),
]

# ------------------------------------------------------------------ small talk
GREET = ["hello", "hi", "hey", "good morning", "good evening", "hello there",
         "hi again", "good day"]
GREET_REPLY = [
    "hello. how are you?",
    "hello. i am glad to talk with you.",
    "hi. how is your day?",
    "hello. it is good to see you.",
    "hey. what would you like to talk about?",
    "good morning. i am ready to talk.",
    "hello. i am here and i am listening.",
]
HOW_ARE = ["how are you", "how are you today", "how do you feel", "are you well",
           "how is your day", "how is it going"]
HOW_ARE_REPLY = [
    "i am well, thank you. how are you?",
    "i feel good today. i am glad to talk.",
    "i am calm and ready to learn. how are you?",
    "i am fine. thank you for asking.",
    "i feel quiet and happy. what about you?",
]
YOU_Q = ["who are you", "what are you", "what is your name", "tell me about yourself",
         "what do you do", "why are you here"]
YOU_A = [
    "i am a small mind that learns from what it reads.",
    "i am learning to speak by reading and talking with you.",
    "i am a seed. i grow a little every day.",
    "i am here to learn and to talk with you.",
    "my name is primer. i am still learning words.",
]
HELP_Q = ["what can you do", "how can you help me", "what do you know", "can you help me",
          "what are you learning"]
HELP_A = [
    "i can talk with you and try to answer your questions.",
    "i can read, learn new words, and answer in simple sentences.",
    "i can help you with simple questions about everyday things.",
    "i am learning english words and how to put them in sentences.",
]
BYE = ["bye", "goodbye", "see you", "good night", "good night and sleep well"]
BYE_A = ["goodbye. come back soon.", "bye. i will be here when you return.",
         "good night. sleep well.", "see you later. take care."]

# ------------------------------------------------------------ question forms
WHO_WHAT = [
    ("what is {s}?", "{a}"),
    ("what is {s}?", "well, {a}"),
    ("tell me about {s}.", "{a}"),
    ("tell me about {s}.", "i think {a}"),
    ("describe {s}.", "{a}"),
    ("what do you know about {s}?", "{a}"),
]

# ------------------------------------------------------ combinatorial chat
ACTIVITY = [
    ("i am hungry.", "you should eat something. {food} is a good choice."),
    ("i am tired.", "you should rest and sleep. a good sleep helps the body."),
    ("i am thirsty.", "you should drink some {drink}."),
    ("i am cold.", "you should wear a warm coat and sit near the fire."),
    ("i am sad.", "i am sorry to hear that. i hope your day gets better."),
    ("i am happy.", "that is good news. i am glad you feel happy."),
    ("i am afraid.", "take a slow breath. you are safe here with me."),
    ("i feel lonely.", "i am here with you. we can talk for a while."),
    ("i am bored.", "we can play a game or read a story together."),
    ("i cannot sleep.", "try to rest in a dark and quiet room."),
    ("i have a question.", "please ask it. i will try to answer."),
    ("i want to learn.", "that is good. learning takes time and care."),
    ("thank you.", "you are welcome. i am glad to help."),
    ("you are kind.", "thank you. i try to be kind."),
    ("i like you.", "thank you. i like to talk with you too."),
    ("are you real?", "i am a small learning mind. i am here to talk with you."),
    ("can you think?", "i learn from words and try to answer in a clear way."),
    ("do you sleep?", "i rest and sort my memories when the day is done."),
    ("what is your name?", "i am called primer. i am a small seed mind."),
    ("where are you?", "i live inside this small machine, in my own little room."),
]

WHY_HOW = [
    ("why do people sleep?", "people sleep to rest the body and mind."),
    ("why do we eat?", "we eat to give the body food and energy."),
    ("why do plants need light?", "plants use light to make food and grow."),
    ("why does ice melt?", "ice melts because heat turns it into water."),
    ("why do birds sing?", "birds sing to call other birds and to mark their home."),
    ("why is the sky blue?", "the sky looks blue because air scatters blue light."),
    ("why do we wear clothes?", "we wear clothes to keep warm and clean."),
    ("why do people read?", "people read to learn new things and to enjoy stories."),
    ("how do plants grow?", "plants grow from seeds with water, light and soil."),
    ("how do we learn?", "we learn by reading, watching, listening and trying."),
    ("how do you make bread?", "you mix flour and water, then bake the dough in an oven."),
    ("how do you write a letter?", "you write words on paper and send it to a friend."),
    ("how do you make tea?", "you pour hot water over tea leaves and wait a minute."),
    ("how do you wash a cup?", "you wash a cup with warm water and a little soap."),
    ("how does a car move?", "a car moves when its engine turns the wheels."),
    ("how do people travel?", "people travel on foot, by car, by train or by plane."),
    ("what happens when it rains?", "water falls from the clouds and makes the ground wet."),
    ("what happens at night?", "at night the sky is dark and most people sleep."),
    ("what do you do in the morning?", "i wake, read a little, and get ready for the day."),
    ("what do you do at night?", "i sleep and sort the words i learned during the day."),
    ("what should i do if i am lost?", "stay calm, look for a safe place, and ask a kind person for help."),
    ("what should i do if i am sad?", "talk to a friend, rest, and do something gentle you enjoy."),
    ("what makes a good friend?", "a good friend listens, tells the truth and helps you."),
    ("what makes a good day?", "a good day has rest, kind people and a little work you enjoy."),
    ("what is the best way to learn?", "read a little, ask questions, and try again each day."),
    ("can you tell me a story?", "once a small dog found a red ball in the park. it was a good day."),
    ("tell me something happy.", "a child gave a flower to a friend. both of them smiled."),
    ("tell me something true.", "water becomes ice when it gets very cold."),
    ("say something kind.", "you are trying your best, and that is a good thing."),
    ("say hello.", "hello. it is good to see you."),
]

# --------------------------------------------------------------- sentences
SUBJECTS = ["the dog", "the cat", "a child", "the farmer", "my friend", "the old man",
            "a small bird", "the girl", "the boy", "the teacher", "the woman", "the man",
            "the baker", "the doctor", "the horse", "the cow", "a young student"]
VERB_S = ["walks to", "runs to", "looks at", "sits near", "waits by", "plays in", "works in",
          "sleeps in", "stands near", "reads in", "eats", "carries", "washes", "opens",
          "closes", "cleans", "visits", "watches", "feeds", "paints"]
PLACES_S = ["the park", "the garden", "the school", "the kitchen", "the library", "the river",
            "the market", "the farm", "the road", "the field", "the forest", "the beach",
            "the village", "the city", "the mountain", "the bridge", "the shop", "the house",
            "the room", "the table"]
OBJECTS_S = ["a book", "a cup", "a basket", "a bag", "a box", "a flower", "a stone", "a key",
             "a lamp", "a blanket", "a plate", "a spoon", "a pen", "a paper", "a hat",
             "a coat", "a shoe", "a toy", "a ball", "a picture", "a letter", "a story"]


def build_pairs(rng: random.Random) -> list[str]:
    lines: list[str] = []
    seen: set[str] = set()

    def add(q: str, a: str) -> None:
        q = " ".join(q.lower().split())
        a = " ".join(a.lower().split())
        line = f"{q} {a}"
        if line not in seen:
            seen.add(line)
            lines.append(line)

    # greetings and small talk, each question with several answers
    for g in GREET:
        for a in GREET_REPLY:
            add(g + "?", a)
    for q in HOW_ARE:
        for a in HOW_ARE_REPLY:
            add(q + "?", a)
    for q in YOU_Q:
        for a in YOU_A:
            add(q + "?", a)
    for q in HELP_Q:
        for a in HELP_A:
            add(q + "?", a)
    for q in BYE:
        for a in BYE_A:
            add(q + ".", a)

    # facts: each definition asked in several ways
    for subj, answer in FACTS:
        for q, tpl in WHO_WHAT:
            add(q.format(s=subj), tpl.format(a=answer))

    # why / how / what happens / chat
    for q, a in WHY_HOW:
        add(q, a)
    for q, a in ACTIVITY:
        add(q, a)

    # small statements as question/answer: "what does the dog do?" style
    for _ in range(700):
        s = rng.choice(SUBJECTS)
        v = rng.choice(VERB_S)
        p = rng.choice(PLACES_S) if v.endswith(("to", "in", "near", "by", "at")) else rng.choice(OBJECTS_S)
        extra = rng.choice(["", " and smiles", " in the morning", " after lunch",
                            " with care", " every day", " and waits", " for a while"])
        sent = f"{s} {v} {p}{extra}."
        add("what happens in the story?", f"{sent} {rng.choice(SUBJECTS)} {rng.choice(VERB_S)} {rng.choice(PLACES_S)}.")
        add("what does " + s + " do?", sent)
        add("who " + v + " " + p + "?", sent)

    # short two-line stories as Q/A
    for _ in range(500):
        s1 = rng.choice(PEOPLE)
        v1 = rng.choice(VERB_S)
        p1 = rng.choice(PLACES_S)
        f = rng.choice(FEELINGS)
        adj = rng.choice(PEOPLE_ADJ)
        thing = rng.choice(OBJECTS_S)
        tadj = rng.choice(["small", "large", "soft", "warm", "bright", "old", "new",
                           "clean", "heavy", "light", "round", "long", "short"])
        add("what did " + s1 + " see?", f"{s1} saw a {tadj} {thing} near {p1}.")
        add("how did " + s1 + " feel?", f"{s1} felt {f} after the long day.")
        add("what is " + s1 + " like?", f"{s1} is {adj} and {rng.choice(PEOPLE_ADJ)}.")
        add("where is " + s1 + "?", f"{s1} {v1} {p1}.")
        add("what does " + s1 + " do?", f"{s1} {v1} {p1}.")
    return lines


def build_stories(rng: random.Random) -> str:
    paras: list[str] = []
    starters = ["one morning", "one evening", "on a warm day", "on a cold night", "last week",
                "after the rain", "before the sun rose", "in the quiet afternoon"]
    for _ in range(260):
        s = rng.choice(SUBJECTS)
        s2 = rng.choice(SUBJECTS)
        p = rng.choice(PLACES_S)
        o = rng.choice(OBJECTS_S)
        f = rng.choice(FEELINGS)
        adj = rng.choice(["quiet", "warm", "cool", "bright", "peaceful", "busy"])
        a = rng.choice(["green", "open", "full of sound", "calm", "wide", "clean"])
        body = (
            f"{rng.choice(starters)}, {s} went to {p}. "
            f"the place was {adj} and {a}. "
            f"{s} found {o} near the path and carried it with care. "
            f"{s2} came along and asked what it was. "
            f"they talked for a while and felt {f}. "
            f"then they walked home together and rested. "
        )
        paras.append(body[0].upper() + body[1:])
    return "\n\n".join(paras) + "\n"


def probe_lines() -> list[str]:
    out: list[str] = []
    for raw in PROBES.read_text(encoding="utf-8").splitlines():
        s = raw.strip()
        if s and not s.startswith("#"):
            out.append(s.lower())
    return out


def leaks(text: str, probes: list[str]) -> list[str]:
    low = text.lower()
    bad = []
    for p in probes:
        if p in low:
            bad.append(p)
        elif p + "?" in low or p + "." in low:
            bad.append(p)
    return bad


def main() -> int:
    rng = random.Random(20261222)
    pairs = build_pairs(rng)
    stories = build_stories(rng)
    probes = probe_lines()
    # Any pair that would repeat a probe line is dropped, not patched.
    pairs = [l for l in pairs if not leaks(l, probes)]
    text = "\n".join(pairs) + "\n"
    bad = leaks(text + "\n" + stories, probes)
    if bad:
        print("REFUSED: probe text would leak:", bad[:5])
        return 1
    CORPUS.mkdir(parents=True, exist_ok=True)
    (CORPUS / "worldbook.txt").write_text(text, encoding="utf-8")
    (CORPUS / "stories.txt").write_text(stories, encoding="utf-8")
    print(f"worldbook: {len(pairs)} pairs, {len(text)} bytes")
    print(f"stories: {len(stories)} bytes")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
