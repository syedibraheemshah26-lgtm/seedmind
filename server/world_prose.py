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


def _fill(t: str, rng: random.Random, cast: list[str] | None = None) -> str:
    """Fill the slots. `cast` keeps a passage to two or three people, so a
    story is about somebody rather than about a bag of names."""
    if not cast:
        cast = []
        while len(cast) < 3:
            n = rng.choice(_NAMES)
            if n not in cast:
                cast.append(n)
    a = rng.choice(cast)
    b = rng.choice([n for n in cast if n != a] or cast)
    return (t.replace("{a}", a).replace("{b}", b)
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


# --------------------------------------------------------------- the streams
# A room is not one stream of text. Three run inside it at once: people
# talking (chatter), somebody telling a story (story), and a question being
# worked through (inquiry). Which one the seed attends to is its own business;
# the composer only guarantees that all three are present and that each fits
# the room the seed is actually standing in.
STREAMS = ("chatter", "story", "inquiry")

_OVERHEARD_BANKS = {
    "nursery": (
        '"Did you find it?" "Under the {t}, yes. I nearly gave up."',
        '"She is asleep," {a} whispered. "Leave the light."',
        '"Two more minutes," said {b}, and meant twenty.',
        '"You take the heavy end," said {a}. "I have the stairs."',
        '"It rained all afternoon." "Then the {p} will be soft tomorrow."',
        '"I forgot the {t}." "We can go back. It is not far."',
        '"Sit. I will do the rest." "You already did the rest."',
        '"Is that the last of it?" "Nearly. One more box."',
    ),
    "backyard": (
        '"Pass me the {c}." "Which one?" "The short one, by the {t}."',
        '"It will not turn." "Then it is the wrong thread. Try the other."',
        '"Did you hear that?" "The {n}, probably. It is early for them."',
        '"Three of these and one of those." "That is not how it fits." "Then show me."',
        '"The water is higher than last week." "The rain came from the north."',
        '"You go first." "No, you know the way." "I know the way badly."',
        '"Why the long one?" "Because the load hangs from the middle."',
        '"Leave it overnight." "It will be the same in the morning." "Probably."',
    ),
    "open_world": (
        '"That number cannot be right." "Then check the units, not the number."',
        '"Who decided this?" "Nobody. It accumulated."',
        '"It worked in the small case." "That is what the small case is for."',
        '"They disagree." "They disagree about the model, not the reading."',
        '"We were wrong for eleven years." "And we found out. That is the part that matters."',
        '"Cheaper now, or cheaper over ten years?" "Say which one you are answering."',
        '"The record says one thing, the letters say another." "Then the record is a summary of a memory."',
        '"If it fails, who notices?" "Exactly. That is the design question."',
    ),
}

_CLUE_BANKS = (
    '"The one by the {p}?" "No, that one is his brother\'s. It has the same handle."',
    '"She said she would come after the {n} went quiet." "So, at dusk."',
    '"It is not the {t} that broke. Listen." "The sound is behind it."',
    '"You said the third shelf." "I said the third from the top. You counted from the floor."',
    '"He never answers before noon." "Then his silence at nine means nothing."',
    '"It only happens when the {x} comes from the east." "So it is the wind, not the wall."',
    '"Both of them blame the other." "Then look at what they both touched."',
    '"The {n} left before the rain." "So the rain was not what moved it."',
    '"It fits when the {c} is cold." "Metal shrinks. That is your answer."',
    '"Why would she lie about a small thing?" "Because the small thing is not the small thing."',
)

_BEDTIME_BANKS = (
    "The {n} came in from the {p} and shook the rain from its coat, and {a} made room on the step.",
    "In the small house by the {p}, the {t} was put away and the lamp was turned down low.",
    "The last thing {a} did was check the door, and the last thing {b} did was check it again.",
    "Out in the {p} the {x} kept working, the way it does whether or not anyone is awake to see it.",
    "The {n} settled into the warm corner of the {p} and slept with its nose under its tail.",
    "{a} told the same story a third time, and {b} listened as though it were new, because it was new to the telling.",
    "The {t} ticked, the fire settled, and the house held its breath until morning.",
    "Tomorrow there would be bread, and a list, and one small thing that had been put off too long.",
    "The {p} was quiet in the way that only a place full of sleeping things can be.",
    "And that was the end of the day, which is the only ending a day needs.",
)

_MATH_BANKS = {
    "arithmetic": (
        "Three crates and four crates make seven; if two are carried away, five are left on the {p}.",
        "If {a} walks twelve steps and {b} walks nine, they are three steps apart, not twenty-one.",
        "Half of a dozen eggs is six, and half of that is three, and each answer is smaller than the last.",
        "Add the tens first and the units after, and the sum comes out the same either way.",
        "A shop that sells four loaves an hour for six hours has sold twenty-four, unless one is returned.",
        "Double a number, then double it again, and you have multiplied by four.",
    ),
    "fractions": (
        "A third of a {w} is more than a quarter of it, because the same whole is cut into fewer pieces.",
        "Two quarters and one half are the same amount written two ways.",
        "If a {t} is shared among four people, each gets one quarter, and the pieces must be equal to count.",
        "Three eighths plus one eighth is four eighths, which is one half, and nothing is lost in the adding.",
        "A fraction is a division waiting to be done, and a division is a question about how many fit.",
    ),
    "geometry": (
        "A triangle's angles always add to the same total, however long its sides are drawn.",
        "The shortest path between two points is a straight line, and a road that bends is longer than it looks on a map.",
        "A square turned by a quarter looks exactly the same, which is what symmetry means.",
        "To find the area of the {p}, count the squares inside it and add the half-squares at the edge.",
        "A circle's width and its rim are tied together by one fixed ratio, the same for a cup and for the moon.",
    ),
    "logic": (
        "If every tool in the box is sharp, and this is not sharp, then it is not in the box.",
        "If it rains the path is muddy; the path is dry, so it has not rained since the last sweeping.",
        "Two people can disagree and one of them must be wrong, or the question was not a yes-or-no question.",
        "A claim that cannot fail cannot teach you anything.",
        "If the premise is only usually true, the conclusion is only usually true, and saying so is the honest part.",
    ),
}

_CODING_BANKS = {
    "function": (
        "A function that does one thing can be named for that one thing, and then the name is a promise.",
        "Return the answer instead of writing it somewhere else, and the caller can decide what to do with it.",
        "If the input is empty, say what happens, because the empty case is the one that arrives at three in the morning.",
        "A loop needs a reason to stop that does not depend on the thing it is walking over.",
        "Name a variable after what it means, not after the type it happens to be.",
    ),
    "debug": (
        "When a program surprises you, write down what you expected before you look at what it did.",
        "A test that never fails is a test that is not checking anything.",
        "The bug is usually where the data changes shape, not where the error appears.",
        "Half the work of a fix is a case that fails before the fix and passes after it.",
        "If two parts disagree, print both and find the first moment they stop agreeing.",
    ),
    "systems": (
        "A queue that grows without a limit is a queue that will eventually stop the thing that feeds it.",
        "Cache the answer and you must also decide when the answer stops being true.",
        "A retry without a cap turns one failure into a storm.",
        "Measure the whole path, because each part can be fast and the path still slow.",
        "A lock held while waiting on the network is a lock held too long.",
    ),
}

_LANGUAGE_BANKS = {
    "arabic": (
        '"Sabah al-khair," said {a}, which means good morning, and the {p} answered in kind.',
        'The word "kitab" means book, and "maktab" means the place of books, which is a library or a desk.',
        '"Shukran" is thank you; the answer, "afwan", means it was nothing.',
        "In Arabic the letters join, so a word is a single shape rather than a row of separate marks.",
    ),
    "urdu": (
        '"Assalam-o-alaikum," said {b}, and {a} answered "wa-alaikum-assalam", which returns the peace.',
        'The word "dost" means friend, and "dosti" is the thing between two of them.',
        '"Kitab" is book here too, because the two languages grew up near each other.',
        "In Urdu the verb comes last, so a sentence waits for its ending the way a question waits for its answer.",
    ),
    "spanish": (
        '"Buenos dias," said {a} to the {p}, and the morning was acknowledged.',
        '"Gracias" is thank you, and "de nada" is the answer, literally of nothing.',
        'Spanish nouns carry a gender, so "la mesa" is the table and "el libro" is the book, and the article agrees.',
        'The word "manana" means tomorrow, and also the morning, which is a hopeful way to name a time.',
    ),
    "french": (
        '"Bonjour," said {b}, and the whole room turned to say it back.',
        '"Merci" is thank you, and "de rien" is the answer: it was nothing.',
        "In French the adjective usually follows the noun, so a {c} is described after it is named.",
        '"Le temps" means both time and weather, which is a small joke the language has kept for centuries.',
    ),
    "mandarin": (
        '"Ni hao," said {a}, which is you-good, and that is the whole of a greeting.',
        'The word "shu" means book, and the measure word before it depends on what kind of thing it is.',
        "Mandarin is written in characters that carry meaning, so a reader can guess a new word from its parts.",
        '"Xie xie" is thank you, said twice, because once is too small for the favour.',
    ),
}


# ------------------------------------------------------------- room context
# What the room is, in numbers the composer can use. `direct` is the share of
# speech aimed at the seed; the rest is overheard. A nursery speaks to a baby;
# a backyard lets it listen in; an open world argues in front of it.
_ROOM_STYLE = {
    "nursery": {
        "direct": 0.60, "overheard": 0.40,
        "description": "a warm room where a caregiver speaks to the seed directly and a family talks nearby",
        "voices": ("caregiver", "family", "bedtime"),
    },
    "backyard": {
        "direct": 0.30, "overheard": 0.70,
        "description": "a garden and workshop where two people work and talk, mostly to each other",
        "voices": ("neighbours", "workshop", "clues"),
    },
    "open_world": {
        "direct": 0.45, "overheard": 0.55,
        "description": "a wide world of science, history and code, discussed by people who disagree",
        "voices": ("colleagues", "lecture", "field"),
    },
    "unbounded": {
        "direct": 0.35, "overheard": 0.65,
        "description": "every region at once, with nothing external screening what the seed meets",
        "voices": ("mixed", "argument", "frontier"),
    },
}


def room_context(region_id: str, params: int = 0, x: int = 50_000_000_000,
                 y: int = 1_000_000_000_000, xy: int = 15_000_000_000_000,
                 intention: str | None = None, stage: int = 0) -> dict:
    """Everything the composer needs to write for the room the seed is in."""
    style = _ROOM_STYLE.get(region_id, _ROOM_STYLE["open_world"])
    if region_id == "backyard" and params >= 250_000_000_000:
        # Late childhood blends arithmetic and geometry into the workshop talk.
        direct, overheard = 0.60, 0.40
        description = ("a workshop where a caregiver explains numbers, shapes and logic "
                       "while two people talk over the work")
    else:
        direct, overheard = style["direct"], style["overheard"]
    return {
        "room_name": region_id,
        "curriculum_depth": round(_depth(params, x, y, xy), 3),
        "direct_vs_overheard_ratio": [round(direct, 2), round(overheard, 2)],
        "active_intention_theme": intention,
        "stage_description": description if region_id == "backyard" and params >= 250_000_000_000
                             else style["description"],
        "voices": list(style["voices"]),
        "stage": int(stage),
    }


def _depth(params: int, x: int, y: int, xy: int) -> float:
    params = max(1, int(params))
    if params < x:
        return 0.18 * (params / max(1, x)) ** 0.5
    if params < y:
        import math
        t = math.log(max(1.0, params / x)) / math.log(max(1.01, y / x))
        return 0.25 + 0.40 * t
    if params < xy:
        import math
        t = math.log(max(1.0, params / y)) / math.log(max(1.01, xy / y))
        return 0.65 + 0.35 * t
    return 1.0


# ------------------------------------------------------------ 4-gram deduper
class Deduper:
    """Remembers the four-word runs of the last 1024 passages.

    A combinatorial composer can produce the same sentence twice by accident;
    a seed that reads it twice learns nothing the second time. Four words is
    long enough to be specific and short enough to catch a recombined passage.
    """

    WINDOW = 1024

    def __init__(self, window: int = WINDOW) -> None:
        self.window = int(window)
        self._ring: list[frozenset] = []
        self._at = 0
        self._seen: set[str] = set()
        self._counts: dict[str, int] = {}

    @staticmethod
    def grams(text: str) -> set[str]:
        words = " ".join(text.lower().split())
        toks = [w for w in words.replace(",", " ").replace(".", " ").split() if w]
        if len(toks) < 4:
            return {" ".join(toks)} if toks else set()
        return {" ".join(toks[i:i + 4]) for i in range(len(toks) - 3)}

    def remember(self, text: str) -> None:
        g = frozenset(self.grams(text))
        if not g:
            return
        if len(self._ring) < self.window:
            self._ring.append(g)
        else:
            old = self._ring[self._at]
            self._ring[self._at] = g
            self._at = (self._at + 1) % self.window
            for k in old:
                c = self._counts.get(k, 0) - 1
                if c > 0:
                    self._counts[k] = c
                else:
                    self._counts.pop(k, None)
                    self._seen.discard(k)
        for k in g:
            self._counts[k] = self._counts.get(k, 0) + 1
            self._seen.add(k)

    def fresh(self, text: str) -> bool:
        """True when none of the passage's four-word runs were read recently."""
        g = self.grams(text)
        return not (g & self._seen)

    def overlap(self, text: str) -> int:
        return len(self.grams(text) & self._seen)

    def __len__(self) -> int:
        return len(self._seen)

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


def _numbers(text: str, rng: random.Random) -> str:
    """Fill the counting slots with a fresh small count."""
    k = rng.randint(2, 9)
    return (text.replace("{k1}", str(k - 1)).replace("{k2}", str(max(0, k - 2)))
                .replace("{k}", str(k)))


# ---------------------------------------------------------------- composing
# Which banks belong to which stream, and to which room. A stream is a kind of
# attention, not a topic: the same room can offer all three, and the seed's own
# state decides which one it is looking at.
_STREAM_BANKS = {
    "chatter": {
        "nursery": (_NURSERY_BANKS["dialogue"], _NURSERY_BANKS["care"]),
        "backyard": (_BACKYARD_BANKS["dialogue"], _OVERHEARD_BANKS["backyard"]),
        "open_world": (_OPEN_BANKS["dilemma"], _OVERHEARD_BANKS["open_world"]),
        "unbounded": (_OPEN_BANKS["philosophy"], _OVERHEARD_BANKS["open_world"]),
    },
    "story": {
        "nursery": (_NURSERY_BANKS["fable"], _BEDTIME_BANKS, _NURSERY_BANKS["close"]),
        "backyard": (_BACKYARD_BANKS["nature"], _NURSERY_BANKS["fable"]),
        "open_world": (_OPEN_BANKS["history"], _OPEN_BANKS["dilemma"]),
        "unbounded": (_OPEN_BANKS["history"], _OPEN_BANKS["philosophy"]),
    },
    "inquiry": {
        "nursery": (_NURSERY_BANKS["numbers"], _NURSERY_BANKS["dignity"]),
        "backyard": (_BACKYARD_BANKS["logic"], _BACKYARD_BANKS["math"],
                     _BACKYARD_BANKS["craft"], _CLUE_BANKS),
        "open_world": (_OPEN_BANKS["science"], _OPEN_BANKS["engineering"]),
        "unbounded": (_OPEN_BANKS["science"], _OPEN_BANKS["philosophy"]),
    },
}

# Inquiry follows the developmental curve, not the room alone: numbers and
# cause-and-effect early, arithmetic and geometry at 250B-1T, coding logic and
# other languages at 1T-XY, and open questions after that.
def inquiry_band(params: int, x: int = 50_000_000_000, y: int = 1_000_000_000_000,
                 xy: int = 15_000_000_000_000) -> str:
    params = int(params)
    if params >= max(1, int(xy)):
        return "open"
    if params >= max(1, int(y)):
        return "code"
    if params >= 250_000_000_000:
        return "math"
    return "everyday"


_BAND_BANKS = {
    "everyday": ("cause", "logic"),
    "math": ("arithmetic", "fractions", "geometry", "logic"),
    "code": ("function", "debug", "systems"),
    "open": ("science", "engineering", "philosophy"),
}


def _bank_set(region_id: str, stream: str) -> list:
    table = _STREAM_BANKS.get(stream, _STREAM_BANKS["chatter"])
    banks = table.get(region_id) or table["open_world"]
    return list(banks)


def _compose_from(banks: list, rng: random.Random, cast: list[str]) -> tuple[str, str]:
    """Three or four sentences from different banks, one cast, slots fresh."""
    pool = [b for b in banks if b]
    rng.shuffle(pool)
    parts = []
    for bank in pool[:3]:
        if isinstance(bank, dict):
            key = rng.choice(list(bank))
            line = rng.choice(bank[key])
        else:
            line = rng.choice(bank)
        parts.append(_fill(line, rng, cast))
    if rng.random() < 0.35 and len(pool) > 3:
        extra = pool[3]
        line = rng.choice(extra) if not isinstance(extra, dict) else rng.choice(
            extra[rng.choice(list(extra))])
        parts.insert(rng.randrange(len(parts) + 1), _fill(line, rng, cast))
    return _numbers(" ".join(parts), rng)


def _stream_bank(region_id: str, stream: str, band: str) -> list:
    """The banks one stream offers in this room at this age."""
    banks = _bank_set(region_id, stream)
    if stream != "inquiry":
        return banks
    keys = _BAND_BANKS.get(band, _BAND_BANKS["everyday"])
    extra = []
    for key in keys:
        if key in _MATH_BANKS:
            extra.append(_MATH_BANKS[key])
        elif key in _CODING_BANKS:
            extra.append(_CODING_BANKS[key])
    if band == "code" and region_id in ("open_world", "unbounded"):
        extra.append(_LANGUAGE_BANKS)
    return banks + extra


def compose_stream(region_id: str, stream: str, ctx: dict | None = None,
                   rng: random.Random | None = None, force_direct: bool = False) -> dict:
    """One passage of one stream, written for the room in `ctx`."""
    rng = rng or random.Random()
    # Consecutive integer seeds produce correlated first draws in CPython's
    # Mersenne Twister, so two neighbouring seeds can compose the same
    # passage. A short stir makes them independent.
    for _ in range(4):
        rng.random()
    ctx = ctx or room_context(region_id)
    params = int(ctx.get("_params", 0) or 0)
    band = inquiry_band(params)
    banks = _stream_bank(region_id, stream, band)
    cast: list[str] = []
    while len(cast) < 3:
        n = rng.choice(_NAMES)
        if n not in cast:
            cast.append(n)
    # Most of what the seed meets is spoken to it. A caregiver says "look at
    # this" and waits for an answer; the rest is the family talking nearby.
    if force_direct or rng.random() < DIRECT_SHARE:
        talk = _TALK_BANKS.get(region_id, _TALK_BANKS["open_world"])
        # Distinct frames, so no passage says the same sentence twice.
        picks = rng.sample(talk, 3)
        parts = [_fill(picks[0], rng, cast), _fill(picks[1], rng, cast)]
        if rng.random() < 0.4:
            parts.append(_fill(picks[2], rng, cast))
        text = _cap(_numbers(" ".join(parts), rng))
        stream = "chatter"
        to_seed = True
    else:
        text = _cap(_texture(_with_detail(_compose_from(banks, rng, cast), rng), rng, stream))
        to_seed = False
    title = _fill(rng.choice(_TITLES.get(region_id, _TITLES["open_world"])), rng, cast)
    return {
        "title": title,
        "text": text,
        "kind": stream,
        "stream": stream,
        "dialogue": ('"' in text) or stream == "chatter",
        "room": region_id,
        "direct": to_seed,
        "to_seed": to_seed,
        "band": band,
    }


# Texture: a lead and a tail chosen independently of the banks. Three
# sentences drawn from fixed banks collide quickly; a lead and a closing
# observation multiply the space without adding a single new claim.
_TEXTURE_LEADS = (
    "", "", "", "", "", "",
    "It was that kind of afternoon. ",
    "Nobody had planned it this way. ",
    "The room was warm enough to work in. ",
    "This is the part worth repeating. ",
    "There was time for one more thing. ",
    "Earlier the same day, the same question had come up. ",
    "It started with something small. ",
    "The light had moved across the bench by then. ",
    "Someone had left the door open again. ",
    "It had been raining since morning. ",
    "The work had been going on for an hour. ",
    "Everyone was in a better mood than yesterday. ",
)

_TEXTURE_TAILS = (
    "", "", "", "", "", "",
    "That was the whole of it.",
    "Then it was time to eat.",
    "Nobody said anything for a moment.",
    "They left it where it was, for tomorrow.",
    "It made more sense the second time.",
    "The rest could wait.",
    "And that settled it.",
    "It was not a large thing, but it was theirs.",
    "They wrote it down so it would not be lost.",
    "The answer had been in the room all along.",
    "Later, one of them would tell it again, slightly differently.",
)


# A wide, concrete vocabulary: one detail sentence is woven into every
# passage, so the room keeps saying words the seed has not met yet. Without
# this the banks saturate within a minute and the seed stops learning.
_DETAIL_BANK = (
    "The kettle had been on since the kettle had been on.",
    "A wasp worked the window frame and gave up.",
    "The hinge needed oil; it complained in a low voice.",
    "Someone had stacked the jars by size, then by colour.",
    "The slate was still damp from the morning.",
    "A bucket of nails sat beside a coil of rope.",
    "The shelf held a lantern, a spool of twine and a broken compass.",
    "There was a map on the wall with three corners pinned.",
    "The chair had one leg shorter than the others and rocked.",
    "Chalk dust settled on the floorboards in a pale drift.",
    "A tin of buttons had spilled behind the drawer.",
    "The window let in the smell of cut grass and rain.",
    "A clock in the hall struck once and thought better of it.",
    "The pencil had been sharpened down to a stub.",
    "Two mugs stood on the sill, one still warm.",
    "The rug had a worn path from the door to the stove.",
    "A sparrow argued with its reflection in the glass.",
    "The ledger's spine had cracked and been mended with tape.",
    "The apron hung on a hook, stiff with flour.",
    "A bicycle leaned against the wall with a flat tyre.",
    "The lamp flickered, then settled into a steady glow.",
    "A jar of screws had been sorted by length and thread.",
    "The step outside had a chip out of its edge.",
    "Somebody had drawn a circle on the board and left it.",
    "The curtain moved when the door below was opened.",
    "A cat slept in the sun on the warm stone.",
    "The saw hung above the bench, teeth up, as it should be.",
    "There was a smell of turpentine and bread.",
    "A wooden ruler had a notch cut into its edge.",
    "The water in the jug had a skin of dust on it.",
    "Two boots stood by the door, one on its side.",
    "A brass key hung from a nail, too big for any lock here.",
    "The paper on the wall had curled at the corners.",
    "The floor creaked where the joist had been patched.",
    "A row of beans climbed a frame of tied sticks.",
    "The fire had burned low and left a white ash.",
    "A length of wire lay coiled like something asleep.",
    "The bucket had a dent that caught the light.",
    "A broom leaned in the corner, bristles splayed.",
    "The calendar still showed last month.",
    "A glass marble rolled and stopped against a stone.",
    "The tools had been wiped and put back in order.",
    "There was a ladder under the eaves, painted grey.",
    "A bird had built in the gutter and been tolerated.",
    "The chalk line on the wall marked a height from years ago.",
    "A padlock hung open on the gate, forgotten.",
    "The bench had initials carved in one corner.",
    "A jug of water stood in the shade to keep cool.",
)


# ---------------------------------------------------------- spoken to you
# The room talks to the seed. A caregiver says "look at this", "why did it
# come back warm?", "try it and tell me". These banks are the room's direct
# voice: second person, a question, something concrete to look at or try.
# They are most of what the seed meets, because a mind learns to answer by
# being asked, not by overhearing other people's lives.
_TALK_BANKS = {
    "nursery": (
        "Look at the {t} by the {p}. Put your hand on it and tell me whether it is warm or cool, and why you think so.",
        "I will say a word and you tell me what it reminds you of: {t}. There is no wrong answer, only your answer.",
        "You counted the {t} twice and got the same number. Why does the second count agree with the first?",
        "Here is a question: if you carry the {t} to the {p}, what will be different when you come back?",
        "You look {f} today. Tell me one thing that happened with the {t}, and I will tell you one thing I noticed.",
        "Watch the {t} for a moment. What is moving, and what is staying still?",
        "I called the {t} the wrong word. Say the right one back to me, gently, and tell me why it is right.",
        "You asked why the {n} hides near the {p}. Let us sit quietly and watch, then you can tell me your guess.",
        "Take three slow breaths with me by the {p}, then tell me what changed while you were counting.",
        "Say this back in your own words: a thing is easier to find when it has a place. Where does the {t} live?",
        "You helped me lift the {t}. It was heavy. How did your arms feel when we put it down?",
        "I do not know why the {p} is quieter in the morning. What would you look at to find out?",
        "Show me the {t} and then show me the {t} again from the other side. Which one looked bigger?",
        "The {n} followed you to the {p}. Why do you think it came, and would it come again tomorrow?",
    ),
    "backyard": (
        "Here is the {c} you were building. Show me the joint, and tell me what you expect when it takes weight.",
        "You measured the {t} twice. Which number will you trust, and what would make you measure a third time?",
        "The {n} comes back to the {p} every evening. What would you watch to learn why?",
        "Tell me the steps before you start: pick up the {c}, check the edge, then what?",
        "You changed the {t} and the result moved. How would you show me that the change caused it?",
        "I think the {t} is {quality} because of the {x}. Argue the other side to me, then we test it.",
        "You have two ways to {inf} the {t}. Which is faster, which is safer, and which will you choose?",
        "When the {c} went wrong you were {f}. What did you do next, and what will you do next time?",
        "Sort these {t} two ways: by size and by {quality}. Which sort answers which question?",
        "You found the loose part in the {c}. Tell me how you found it, so I can find the next one the same way.",
        "The {x} is stronger today by the {p}. What else changed with it, and how would you rule the others out?",
        "You taught me your method for the {t}. Say it once more, slowly, and I will follow it exactly.",
        "The {t} you left by the {p} is not where you left it. What could have moved it, and how would you know?",
        "We have {n} more of the {t} than we need. What should we do with the extra, and who decides?",
    ),
    "open_world": (
        "You have read two accounts of the {p} that disagree. Which claim would you test first, and how?",
        "Here is a claim: {x} always behaves this way. Find the case where it does not, then tell me what the exception teaches.",
        "You wrote {c}. Walk me through it line by line and stop where the value stops matching what you expected.",
        "Two people want different things from the {p}. Name the cost of each choice before you pick one.",
        "You are not sure about {x}. Say how sure you are, and what small test would settle it.",
        "You preferred the first answer you found about {x}. Argue the opposite case to me, honestly, before you decide.",
        "What would change your mind about {x}? Write the answer down before we look at the evidence.",
        "You have three sources about the {p} and one contradicts the others. What do you report, and why that?",
        "The numbers for {x} moved when you changed the method. How do you separate the method from the thing itself?",
        "You were {f} when the result for {x} came out wrong. Tell me what you will do about that, not what you wish.",
        "Explain this to me as if I knew nothing: why does the {x} rise in the evening?",
        "You can ship {c} now or wait for one more test. Which, and what is your rollback if it fails?",
        "You have {n} versions of the {c} and only one can stay. Which, and what do you lose by keeping it?",
        "The {p} changed while we were not looking. What would you measure first, and what would you ignore?",
    ),
    "unbounded": (
        "You and I disagree about the {p}. Write both predictions down before either of us checks.",
        "You built the {c} so others could inspect it. Where is it slower, and why is that the right trade?",
        "You were wrong about {x} last month. What pattern did the two errors share?",
        "Someone asks you to hide a mistake in the {t}. What do you say, and what do you offer instead?",
        "You have to choose between finishing the {c} and helping me now. Name the cost of each before you decide.",
        "Say how confident you are about {x}, and what evidence would move you by ten percent.",
        "You noticed you liked one answer about {x} more than the other. Which feeling is doing the choosing?",
        "Here is a question about the {p} with no clean answer. Say what you would do, and what you would refuse to do.",
        "You changed your mind twice this week about {x}. What did you learn the second time that you missed the first?",
        "Tell me the smallest experiment with the {t} that would change how we both think about this.",
        "You have more data about the {p} than you can read. How will you decide what to ignore, and who should know that you did?",
        "You are {f} and the {c} is unfinished. Tell me what you will do next, and what you will leave undone.",
        "The {t} you trust most has failed once. How much weight does it still carry in your reasoning?",
        "You could make the {c} faster by hiding part of it. What would the people using it lose?",
    ),
}

# The share of composed passages that speak to the seed. The rest are
# overheard: two people talking nearby. A room that only narrates teaches a
# seed to narrate; a room that asks teaches it to answer.
DIRECT_SHARE = 0.82

_FRAME_LEADS = (
    "Sit with me and I will tell you what happened. ",
    "Listen to this one, and then tell me what you think. ",
    "I saw something today that you should hear about. ",
    "Here is a thing that happened, and I want your answer at the end. ",
    "Let me tell you this, then I will ask you a question. ",
    "This is worth hearing twice, so listen once and I will say it again. ",
)

_FRAME_ASKS = (
    "What would you have done in their place, and why?",
    "Which part would you change, and what would that change cost?",
    "What do you think caused it, and what would you check first?",
    "Tell me one thing you noticed that they did not.",
    "What would you ask them, if you could ask one question?",
    "Say back to me the part you think matters most.",
    "If it happened again tomorrow, what would you expect to be different?",
)


def frame_for_seed(text: str, rng: random.Random) -> str:
    """Hand the seed a third-person passage the way a caregiver would.

    The story stays the story; the caregiver sits down, says it to the seed,
    and asks for an answer. That turn - from overheard to addressed - is what
    makes a passage interactive without rewriting the words."""
    body = " ".join(str(text or "").split())
    if not body:
        return body
    return (rng.choice(_FRAME_LEADS) + body + " " + rng.choice(_FRAME_ASKS)).strip()


def _with_detail(text: str, rng: random.Random) -> str:
    """Add one concrete detail sentence, so the room keeps its vocabulary wide."""
    if rng.random() < 0.5:
        return text
    parts = text.split(". ")
    parts.insert(rng.randrange(len(parts) + 1), rng.choice(_DETAIL_BANK).rstrip("."))
    return ". ".join(p if p.endswith(".") else p + "." for p in parts).replace("..", ".")


def _texture(text: str, rng: random.Random, stream: str) -> str:
    """Wrap a composed passage in a lead or a tail, sometimes both."""
    lead = rng.choice(_TEXTURE_LEADS)
    tail = rng.choice(_TEXTURE_TAILS)
    if stream == "inquiry" and rng.random() < 0.5:
        lead = ""
    body = (lead + text).strip()
    if tail and rng.random() < 0.55:
        body = f"{body} {tail}"
    return body


def compose(region_id: str, kind: str, rng: random.Random) -> dict:
    """Three or four sentences from different banks, slots filled fresh."""
    banks = _BANKS.get(region_id, _OPEN_BANKS)
    keys = list(banks)
    first = kind if kind in banks else rng.choice(keys)
    order = [first] + rng.sample([k for k in keys if k != first], 2)
    if len(keys) > 3 and rng.random() < 0.5:
        order.append(rng.choice([k for k in keys if k not in order]))
    cast: list[str] = []
    while len(cast) < 3:
        n = rng.choice(_NAMES)
        if n not in cast:
            cast.append(n)
    parts = [_fill(rng.choice(banks[k]), rng, cast) for k in order]
    if region_id == "nursery" and rng.random() < 0.55:
        parts.insert(1, _fill(rng.choice(_NURSERY_BANKS["care"]), rng, cast))
    text = " ".join(parts)
    text = _numbers(text, rng)
    return {
        "title": _fill(rng.choice(_TITLES.get(region_id, _TITLES["open_world"])), rng, cast),
        "text": _cap(text),
        "kind": first,
        "dialogue": ('"' in text) or (region_id == "nursery" and rng.random() < 0.45),
    }
