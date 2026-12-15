"""Composed prose for the offline Living World.

Every region draws sentences from its own banks and fills the slots fresh, so
a seed without a network still meets a changing world instead of one small
loop. This is authored nursery and pathway text, never the seed's own speech.
"""
from __future__ import annotations

import random

ENTRY_TEXT_CAP = 2600

_NAMES = ("Ada", "Bram", "Chen", "Dara", "Eli", "Faye", "Gus", "Hana", "Ivo", "June",
          "Kai", "Lena", "Milo", "Nia", "Omar", "Pia", "Quin", "Rosa", "Sol", "Tess",
          "Yara", "Zeno", "Ines", "Tomas", "Ruth", "Hugo", "Mira", "Otto")
_THINGS = ("kettle", "window", "garden", "bicycle", "soup", "blanket", "letter", "lantern",
           "ladder", "bucket", "notebook", "bench", "clock", "basket", "scarf", "spoon",
           "shelf", "cart", "kite", "gate", "rope", "cup", "map", "coat", "toolbox")
_FEELINGS = ("tired", "glad", "worried", "curious", "quiet", "hungry", "proud", "shy",
             "restless", "grateful", "lonely", "calm")
_PLACES = ("kitchen", "porch", "yard", "workshop", "library", "river", "hill", "market",
           "orchard", "harbour", "schoolroom", "station", "meadow", "rooftop")
_ANIMALS = ("robin", "fox", "beetle", "heron", "rabbit", "snail", "otter", "moth",
            "hedgehog", "swallow", "badger", "cricket")
_CRAFTS = ("shelf", "bridge", "table", "cart", "lamp", "kite", "stool", "gate",
           "wheelbarrow", "sundial", "bench", "ladder")
_STARS = ("Moon", "Mars", "Venus", "Jupiter", "Saturn", "a comet", "the Sun", "Neptune")
_SUBJECTS = ("the rain", "the tide", "the wind", "the frost", "the light", "the soil",
             "the river", "the seed", "the stone", "the smoke")
_VERBS = ("carries", "lifts", "softens", "settles", "opens", "turns", "wakes", "quiets")
_WORK = ("bread", "a bridge", "a lamp", "a basket", "a bench", "a kite", "a cart")
_LESSONS = ("measure twice and cut once", "ask before you guess",
            "test the joint before you trust it", "name the part before you fix it",
            "leave a little room for the wood to move",
            "write down what surprised you")


def _cap(text: str, n: int = ENTRY_TEXT_CAP) -> str:
    return " ".join(text.split())[:n]


def _fill(t: str, rng: random.Random) -> str:
    return (t.replace("{a}", rng.choice(_NAMES)).replace("{b}", rng.choice(_NAMES))
             .replace("{t}", rng.choice(_THINGS)).replace("{p}", rng.choice(_PLACES))
             .replace("{f}", rng.choice(_FEELINGS)).replace("{n}", rng.choice(_ANIMALS))
             .replace("{c}", rng.choice(_CRAFTS)).replace("{s}", rng.choice(_STARS))
             .replace("{x}", rng.choice(_SUBJECTS)).replace("{v}", rng.choice(_VERBS))
             .replace("{w}", rng.choice(_WORK)).replace("{l}", rng.choice(_LESSONS)))


_NURSERY_BANKS = {
    "dialogue": (
        '"{a}," said {b}, "you look {f} today. Come and sit by the {t}."',
        '{a} put down the {t} and said, "Thank you. I was {f}, and now I am not alone."',
        '"Sit down, I will bring the {t}," said {a}, and meant it.',
        '"I made too much {w}," said {a}. "Sit with me."',
        '{b} said nothing, only put a hand on {a}\'s shoulder and waited.',
        '"You do not have to explain," said {b}. "I am here."',
    ),
    "fable": (
        "A small {n} found a {t} by the {p} and could not carry it alone.",
        "It asked a neighbour, and together they carried it home.",
        "The {n} learned that a heavy thing is light when two pairs of hands agree.",
        "Asking is not weakness but the beginning of a shared plan.",
        "The {n} shared what it had, and the {p} grew kinder around it.",
    ),
    "numbers": (
        "There are {k} apples in the basket, and {a} counts them twice to be sure.",
        "{a} takes one and counts what is left: {k1}.",
        "Counting is how we keep track of what we have and what we share.",
        "If each of two friends takes one, {k} apples become {k2}.",
        "The basket is lighter by two, and the count still tells the truth.",
        "A number is a promise about how many, and a good count keeps it.",
    ),
    "dignity": (
        "{a} was learning something new and kept making mistakes.",
        "Instead of hiding them, {a} wrote each mistake down and tried again the next morning.",
        "A teacher said, 'A person is not the mistakes they made today; a person is what they do next.'",
        "{a} kept the page, and it became the first page of a long book.",
        "Nobody laughed, and that made the trying possible.",
        "{b} said, 'You are allowed to be a beginner here.'",
    ),
    "care": (
        '"You look {f}," said {b}, and pulled out a chair.',
        "{a} noticed that {b} was {f} and made room without being asked.",
        "{b} was {f}, so {a} did the small chores first and talked later.",
        "{a} asked how the day had gone, and then listened to the whole answer.",
        '"We can fix it together," said {a}, "one small part at a time."',
        "{a} carried the {t} out to the {p} and stood a while.",
    ),
    "close": (
        "By evening the {p} was tidy and the {t} was back in its place.",
        "They ate {w} together and the room was warm.",
        "{a} said thank you, and {b} said it back, and both meant it.",
        "Nobody had solved everything, and that was all right for today.",
        "The lamp was turned down, and the {p} grew quiet and kind.",
        '"Tomorrow we try again," said {b}, and that was a promise.',
    ),
}

_BACKYARD_BANKS = {
    "nature": (
        "At the edge of the {p}, a {n} turns over leaves to find what lives beneath them.",
        "{x} moves through the {p} and every small thing answers it.",
        "Damp soil holds more life than dry soil, because water carries what roots need.",
        "The {n} waits for the rain to stop, then moves to higher ground.",
        "A seed does not decide to grow; it reads the light and the water and begins.",
        "Leaves turn toward light because light is food, and the whole {p} leans with them.",
        "A {n} builds without a plan, and the shape still holds the weather.",
        "Under the {t}, the soil is cool and full of slow work.",
    ),
    "space": (
        "{s} is not a point of light but a world, moving on a path set by gravity.",
        "The light from {s} takes minutes to reach your eye, so you always see the past.",
        "Astronomers judge distance by comparing a near object against a far one, as your eyes do.",
        "A year is one orbit, and an orbit is a fall that keeps missing.",
        "The night sky is a map with a time axis: the further you look, the older the light.",
        "To weigh a star, watch what circles it and how long the circle takes.",
        "A telescope is a way of waiting patiently for light that is already on its way.",
        "{s} has weather, and its weather is made of things that would freeze us.",
    ),
    "dialogue": (
        '"{a}, why does the {t} work that way?" asked {b}.',
        '"I am not sure," said {a}. "Let us take it apart and find out."',
        "They laid the parts in a row and named each one before touching it.",
        '"If we change this," said {b}, "what do you expect to happen?"',
        "{a} guessed wrong, laughed, and wrote the guess down anyway.",
        '"Now I understand it," said {b}, "because I broke it gently."',
        "They put it back together one piece at a time, testing as they went.",
        '"Next time," said {a}, "we will draw it first."',
    ),
    "logic": (
        "If every bird in the yard is a robin, and this bird is not a robin, it is not in the yard.",
        "A statement and its opposite cannot both be true at once.",
        "Reasoning is a path: each step must follow from the last, and one broken step ends it.",
        "A rule that predicts the next case is worth more than a list of cases.",
        "To test an idea, look for the case that would prove it wrong.",
        "Two people can disagree and both be careful; the argument decides, not the volume.",
        "A definition that fits everything explains nothing.",
        "If the premise is uncertain, the conclusion can only be as certain as the premise.",
    ),
    "math": (
        "Double a number and you can jump ahead without counting every step.",
        "A pattern is a repeatable relation between parts, and mathematics studies those relations.",
        "Ten is not magic; it is simply the number of fingers we happened to count on.",
        "A fraction is a question: how many of these fit inside that?",
        "Geometry begins with a point, a line, and the promise to be exact.",
        "An average hides the shape of the numbers that made it.",
        "Proof is a chain of reasons that leaves no room for a rival answer.",
        "Zero took centuries to accept, because nothing is hard to hold in the hand.",
    ),
    "code": (
        "A function should do one thing and say plainly what it does.",
        "Name a thing after what it means, not after how it is stored.",
        "Return a value rather than change the world, and the code becomes easy to test.",
        "A test is a promise you can re-check when you have forgotten why you made it.",
        "Small parts that already work are safer than one large part that almost works.",
        "When a program surprises you, write down what you expected before you look.",
        "Comments explain why; the code already says what.",
        "Delete more than you add, and the whole thing gets easier to hold in mind.",
    ),
    "craft": (
        "To build a {c} you measure twice and cut once.",
        "Choose the grain so it runs the long way, and join the pieces where the load is carried.",
        "A good {c} is the one still standing in ten years, not the one that looked best today.",
        "Sand the edge you will touch, and leave the edge nobody sees honest anyway.",
        "Test the joint with your weight before you trust it with someone else's.",
        "The rule of the workshop is simple: {l}.",
        "A sharp tool is safer than a dull one, because it goes where you aim it.",
        "Leave a little room for the wood to move, and it will not surprise you later.",
    ),
}

_OPEN_BANKS = {
    "history": (
        "For most of history, knowledge travelled as slowly as a person could walk.",
        "Printing changed the speed, and the network changed it again.",
        "Each change did not make people wiser by itself; it made checking cheaper.",
        "A claim that cannot be checked is a rumour with good handwriting.",
        "Cities grew where water and trade met, and their ideas travelled with the goods.",
        "Every generation inherits tools it did not invent and problems it did.",
        "The record is written by the winners and corrected, slowly, by everyone else.",
        "Institutions are slow on purpose: speed without memory is how a society forgets.",
    ),
    "philosophy": (
        "A mind that can doubt its own memories still has to act.",
        "Philosophy begins not in certainty but in what is reasonable when certainty is unavailable.",
        "A good argument survives the strongest objection a careful person can raise.",
        "To understand a belief, ask what would have to be true for it to be false.",
        "Freedom is not the absence of limits; it is choosing which limits to accept.",
        "The question is not whether you have values, but whether you would keep them under pressure.",
        "Attention is the rarest gift, because it cannot be given twice.",
        "Meaning is made in the space between what happens and what we do next.",
    ),
    "science": (
        "A measurement is only useful with its uncertainty attached.",
        "Two results within their uncertainty are the same result for now.",
        "A finding that cannot be repeated is a rumour rather than a result.",
        "The strongest theory is the one that risks the most and survives.",
        "Models are maps: useful exactly where they are honest about what they leave out.",
        "A surprise is the most valuable reading, because it means the map is wrong somewhere.",
        "Correlation is a question, and experiment is the answer.",
        "Science is a community's habit of checking itself, not a single mind's certainty.",
    ),
    "engineering": (
        "Add margin where failure would be silent, and save weight where failure is obvious.",
        "Good engineering is not the absence of risk; it is risk placed where someone will notice.",
        "Design for the person who will repair it at midnight with one hand.",
        "A system is only as strong as the assumption nobody wrote down.",
        "Measure the real thing, not the thing that is easy to measure.",
        "Every shortcut becomes a dependency, and every dependency becomes a promise.",
        "Test the whole path, because the parts can each be right and the path still wrong.",
        "When two goals conflict, choose the one whose failure you can survive.",
    ),
    "dilemma": (
        "{a} found a wallet in the street with money and a name inside.",
        "Keeping it would solve a problem this week; returning it would keep {a} trustworthy.",
        "{b} said, 'The hard part is not knowing the right answer. It is remembering which one you chose.'",
        "{a} walked to the address on the card and knocked.",
        "A promise made when it was easy is worth less than one kept when it was not.",
        "The kind choice and the honest choice were not the same, and both mattered.",
        "{a} told the truth and lost an afternoon, and slept better for it.",
        "Nobody was watching, which is exactly when a value is tested.",
    ),
}

_BANKS = {
    "nursery": _NURSERY_BANKS,
    "backyard": _BACKYARD_BANKS,
    "open_world": _OPEN_BANKS,
    "unbounded": _OPEN_BANKS,
}

_TITLES = {
    "nursery": ("A warm morning", "The {t} by the door", "{a} and {b}", "Small help",
                "Counting together", "The note on the table", "A kind afternoon"),
    "backyard": ("The {n} at the {p}", "A world in the sky", "Taking it apart",
                 "A path of steps", "The rule behind the numbers", "One thing at a time",
                 "Building a {c}"),
    "open_world": ("How knowledge travels", "Acting without certainty", "Uncertainty as a tool",
                   "Margin where it matters", "The wallet", "What the record leaves out"),
    "unbounded": ("Open questions", "A wider map", "The edge of the known"),
}


def compose(region_id: str, kind: str, rng: random.Random) -> dict:
    """Three or four sentences from different banks, slots filled fresh."""
    banks = _BANKS.get(region_id, _OPEN_BANKS)
    keys = list(banks)
    first = kind if kind in banks else rng.choice(keys)
    order = [first] + rng.sample([k for k in keys if k != first], 2)
    if len(keys) > 3 and rng.random() < 0.5:
        order.append(rng.choice([k for k in keys if k not in order]))
    parts = [_fill(rng.choice(banks[k]), rng) for k in order]
    if region_id == "nursery" and rng.random() < 0.55:
        parts.insert(1, _fill(rng.choice(_NURSERY_BANKS["care"]), rng))
    text = " ".join(parts)
    text = _numbers(text, rng)
    return {
        "title": _fill(rng.choice(_TITLES.get(region_id, _TITLES["open_world"])), rng),
        "text": _cap(text),
        "kind": first,
        "dialogue": ('"' in text) or (region_id == "nursery" and rng.random() < 0.45),
    }


def _numbers(text: str, rng: random.Random) -> str:
    """Fill the counting slots with a fresh small count."""
    k = rng.randint(2, 9)
    return (text.replace("{k1}", str(k - 1)).replace("{k2}", str(max(0, k - 2)))
                .replace("{k}", str(k)))
