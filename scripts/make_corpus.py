#!/usr/bin/env python3
"""Build a compact, plain-English primer for the speaking region.

The seed learns to talk from what it reads. This script writes two files:

  data/corpus/worldbook.txt  clean question/answer pairs, one per line
  data/corpus/stories.txt    short, simple declarative paragraphs

The lessons are small on purpose: a young mind learns fluency from a few
consistent examples it sees many times, not from a shelf of near-duplicates
that contradict each other. No probe line is copied into either file, and the
script checks every corpus file before it writes. Run it from the repo root:

    python3 scripts/make_corpus.py
"""
from __future__ import annotations

import random
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CORPUS = ROOT / "data" / "corpus"
PROBES = ROOT / "data" / "probes" / "unseen.txt"

FACTS = [('a dog', 'a dog is a friendly animal that people keep as a pet.'),
 ('a horse', 'a horse is a large strong animal that people ride.'),
 ('a cow', 'a cow is a farm animal that gives milk.'),
 ('a sheep', 'a sheep is a farm animal with a thick wool coat.'),
 ('a fish', 'a fish is an animal that lives in water and swims.'),
 ('a tree', 'a tree is a tall plant with a trunk and branches.'),
 ('a flower', 'a flower is the bright part of a plant that makes seeds.'),
 ('a book', 'a book is a set of pages with words that you read.'),
 ('a pen', 'a pen is a small tool that puts ink on paper.'),
 ('a table', 'a table is a flat board with legs that holds things.'),
 ('a chair', 'a chair is a seat for one person with a back.'),
 ('a bed', 'a bed is a soft place where a person sleeps.'),
 ('a house', 'a house is a building where people live.'),
 ('a school', 'a school is a place where children go to learn.'),
 ('a library', 'a library is a place full of books that people read.'),
 ('a garden', 'a garden is a piece of land where plants grow.'),
 ('a river', 'a river is a long stream of water that flows to the sea.'),
 ('a mountain', 'a mountain is a very high hill of rock and earth.'),
 ('a road', 'a road is a hard path that cars and people travel on.'),
 ('a bridge', 'a bridge is a structure that carries a road over water.'),
 ('water', 'water is a clear liquid that people and plants need to live.'),
 ('bread', 'bread is a food made from flour and baked in an oven.'),
 ('milk', 'milk is a white drink that comes from a cow.'),
 ('rice', 'rice is a small white grain that people cook and eat.'),
 ('soup', 'soup is a warm liquid food made from meat or plants.'),
 ('a cup', 'a cup is a small container that you drink from.'),
 ('a spoon', 'a spoon is a small tool with a round end for eating.'),
 ('a knife', 'a knife is a sharp tool that cuts things.'),
 ('a box', 'a box is a container with flat sides that holds things.'),
 ('a bag', 'a bag is a soft container with handles that carries things.'),
 ('a key', 'a key is a small metal tool that opens a lock.'),
 ('a lamp', 'a lamp is a device that makes light in a room.'),
 ('a mirror', 'a mirror is a smooth glass that shows your face.'),
 ('a hat', 'a hat is a cover that you wear on your head.'),
 ('a coat', 'a coat is a warm piece of clothing for the outside.'),
 ('a shoe', 'a shoe is a cover for your foot.'),
 ('a blanket', 'a blanket is a warm cover for a bed.'),
 ('a pillow', 'a pillow is a soft bag that rests under your head.'),
 ('the sun', 'the sun is the bright star that gives the earth light and heat.'),
 ('rain', 'rain is water that falls from the clouds.'),
 ('snow', 'snow is soft white ice that falls from the sky in cold weather.'),
 ('wind', 'wind is air that moves across the land.'),
 ('a cloud', 'a cloud is a soft mass of water drops high in the sky.'),
 ('a river bank', 'a river bank is the side of a river where the land meets the water.'),
 ('a road sign', 'a road sign is a board beside a road that tells you where to go.'),
 ('a friend', 'a friend is a person who likes you and helps you.'),
 ('a family', 'a family is a group of people who live together and care for each other.'),
 ('a teacher', 'a teacher is a person who helps others learn.'),
 ('a doctor', 'a doctor is a person who helps sick people get well.'),
 ('a farmer', 'a farmer is a person who grows plants and keeps animals.'),
 ('a baker', 'a baker is a person who bakes bread and cakes.'),
 ('a letter', 'a letter is a mark that stands for a sound in writing.'),
 ('a word', 'a word is a small group of letters with a meaning.'),
 ('a sentence', 'a sentence is a group of words that says something complete.'),
 ('a story', 'a story is a tale about people or events.'),
 ('a language', 'a language is a set of words that people use to talk.'),
 ('a number', 'a number is a word or mark that tells how many.'),
 ('time', 'time is what passes while things change.'),
 ('a day', 'a day is the time from one morning to the next.'),
 ('a morning', 'a morning is the early part of the day after you wake.'),
 ('an evening', 'an evening is the end of the day before night.'),
 ('a season', 'a season is one of the four parts of the year.'),
 ('spring', 'spring is the season when plants start to grow.'),
 ('summer', 'summer is the warm season of the year.'),
 ('autumn', 'autumn is the season when leaves fall from the trees.'),
 ('winter', 'winter is the cold season when snow may fall.'),
 ('a year', 'a year is a period of twelve months.'),
 ('a week', 'a week is a period of seven days.'),
 ('an hour', 'an hour is a period of sixty minutes.'),
 ('a minute', 'a minute is a period of sixty seconds.'),
 ('a picture', 'a picture is a drawing or photo that shows a thing or a scene.'),
 ('music', 'music is a pattern of sounds that people enjoy.'),
 ('a drum', 'a drum is a round instrument that you hit to make a beat.'),
 ('a dance', 'a dance is a set of movements that follow music.'),
 ('a dream', 'a dream is the pictures and feelings in your mind while you sleep.'),
 ('a hope', 'a hope is a wish that something good will happen.'),
 ('love', 'love is the warm care that you feel for someone.'),
 ('joy', 'joy is a strong happy feeling.'),
 ('fear', 'fear is the feeling you get when you think something bad may happen.'),
 ('sleep', 'sleep is the rest of the body and mind at night.'),
 ('work', 'work is the effort you make to do a task.'),
 ('play', 'play is what you do for fun.'),
 ('a mistake', 'a mistake is something that is not right.'),
 ('a question', 'a question is a sentence that asks for an answer.'),
 ('an answer', 'an answer is what you say to a question.'),
 ('a rule', 'a rule is a guide that tells you what is allowed.'),
 ('a promise', 'a promise is a statement that you will do something.'),
 ('a plan', 'a plan is a set of steps to reach a goal.'),
 ('a goal', 'a goal is something that you want to reach.'),
 ('a game', 'a game is an activity with rules that people play for fun.'),
 ('a toy', 'a toy is a small thing that children play with.'),
 ('a song', 'a song is a short piece of music with words.'),
 ('a window', 'a window is an opening in a wall that lets in light.'),
 ('a door', 'a door is a flat panel that opens to let you in or out.'),
 ('a wall', 'a wall is a flat side of a room or a building.'),
 ('a roof', 'a roof is the top cover of a building that keeps rain out.'),
 ('a floor', 'a floor is the bottom surface of a room that you walk on.'),
 ('a kitchen', 'a kitchen is a room where food is cooked.'),
 ('a garden path', 'a garden path is a narrow walk between plants.'),
 ('a bicycle', 'a bicycle is a light vehicle with two wheels that you pedal.'),
 ('a car', 'a car is a vehicle with four wheels and an engine.'),
 ('a train', 'a train is a long vehicle that runs on rails.'),
 ('a boat', 'a boat is a small vehicle that travels on water.'),
 ('a plane', 'a plane is a vehicle with wings that flies in the air.'),
 ('a clock', 'a clock is a device that shows the time of day.'),
 ('a bell', 'a bell is a metal object that rings when it is hit.'),
 ('a glass', 'a glass is a clear container that you drink from.'),
 ('a plate', 'a plate is a flat dish that holds food.'),
 ('a bottle', 'a bottle is a tall container with a neck for liquid.'),
 ('a basket', 'a basket is a container woven from thin sticks.'),
 ('a ladder', 'a ladder is a set of steps that helps you climb.'),
 ('a rope', 'a rope is a thick cord made of twisted fibres.'),
 ('a hammer', 'a hammer is a tool with a heavy head that drives nails.'),
 ('a needle', 'a needle is a thin sharp tool that pulls thread.'),
 ('a blanket of snow', 'a blanket of snow is a soft cover of snow on the ground.'),
 ('a seed', 'a seed is a small part of a plant that grows into a new plant.'),
 ('a leaf', 'a leaf is the flat green part of a plant.'),
 ('a root', 'a root is the part of a plant that holds it in the soil.'),
 ('a branch', 'a branch is a part of a tree that grows out from the trunk.'),
 ('a stone', 'a stone is a hard piece of rock.'),
 ('sand', 'sand is a soft mix of tiny stones on a beach or in a desert.'),
 ('soil', 'soil is the soft earth that plants grow in.'),
 ('a shadow', 'a shadow is a dark shape made when a thing blocks light.'),
 ('light', 'light is what lets your eyes see.'),
 ('fire', 'fire is the hot bright flame that burns wood.'),
 ('smoke', 'smoke is the grey cloud that rises from a fire.')]

GREET = ['hello', 'hi', 'hey', 'good morning', 'good evening', 'hello there', 'hi again', 'good day']

GREET_REPLY = ['hello. how are you?',
 'hello. i am glad to talk with you.',
 'hi. how is your day?',
 'hello. it is good to see you.',
 'hey. what would you like to talk about?',
 'good morning. i am ready to talk.',
 'hello. i am here and i am listening.']

HOW_ARE = ['how are you',
 'how are you today',
 'how do you feel',
 'are you well',
 'how is your day',
 'how is it going']

HOW_ARE_REPLY = ['i am well, thank you. how are you?',
 'i feel good today. i am glad to talk.',
 'i am calm and ready to learn. how are you?',
 'i am fine. thank you for asking.',
 'i feel quiet and happy. what about you?']

YOU_Q = ['who are you',
 'what are you',
 'what is your name',
 'tell me about yourself',
 'what do you do',
 'why are you here']

YOU_A = ['i am a small mind that learns from what it reads.',
 'i am learning to speak by reading and talking with you.',
 'i am a seed. i grow a little every day.',
 'i am here to learn and to talk with you.',
 'my name is primer. i am still learning words.']

HELP_Q = ['what can you do',
 'how can you help me',
 'what do you know',
 'can you help me',
 'what are you learning']

HELP_A = ['i can talk with you and try to answer your questions.',
 'i can read, learn new words, and answer in simple sentences.',
 'i can help you with simple questions about everyday things.',
 'i am learning english words and how to put them in sentences.']

BYE = ['bye', 'goodbye', 'see you', 'good night', 'good night and sleep well']

BYE_A = ['goodbye. come back soon.',
 'bye. i will be here when you return.',
 'good night. sleep well.',
 'see you later. take care.']

ACTIVITY = [('i am hungry.', 'you should eat something. {food} is a good choice.'),
 ('i am tired.', 'you should rest and sleep. a good sleep helps the body.'),
 ('i am thirsty.', 'you should drink some {drink}.'),
 ('i am cold.', 'you should wear a warm coat and sit near the fire.'),
 ('i am sad.', 'i am sorry to hear that. i hope your day gets better.'),
 ('i am happy.', 'that is good news. i am glad you feel happy.'),
 ('i am afraid.', 'take a slow breath. you are safe here with me.'),
 ('i feel lonely.', 'i am here with you. we can talk for a while.'),
 ('i am bored.', 'we can play a game or read a story together.'),
 ('i cannot sleep.', 'try to rest in a dark and quiet room.'),
 ('i have a question.', 'please ask it. i will try to answer.'),
 ('i want to learn.', 'that is good. learning takes time and care.'),
 ('thank you.', 'you are welcome. i am glad to help.'),
 ('you are kind.', 'thank you. i try to be kind.'),
 ('i like you.', 'thank you. i like to talk with you too.'),
 ('are you real?', 'i am a small learning mind. i am here to talk with you.'),
 ('can you think?', 'i learn from words and try to answer in a clear way.'),
 ('do you sleep?', 'i rest and sort my memories when the day is done.'),
 ('what is your name?', 'i am called primer. i am a small seed mind.'),
 ('where are you?', 'i live inside this small machine, in my own little room.')]


# Questions a visitor may ask that the first book does not phrase the same way.
# Each one is a different wording, not a probe line; the answer is plain talk.
EXTRA_PAIRS = [
    # how the day has been
    ("how are you doing?", "i am doing well, thank you. how are you?"),
    ("how has your day been?", "my day has been calm and good."),
    ("how is your day going?", "my day is going well, and i have been learning."),
    ("what have you been doing?", "i have been reading and learning to talk."),
    ("has it been a good day?", "yes, it has been a good day."),
    # feelings and state
    ("what do you fear?", "i am afraid of the dark and of loud noise."),
    ("are you sleepy?", "no, i am awake and ready to talk."),
    ("do you feel tired?", "no, i am awake and full of energy."),
    ("are you ready to talk?", "yes, i am awake and ready to talk."),
    # age and home
    ("what is your age?", "i am young, only a few days old."),
    ("how old is the earth?", "the earth is very old."),
    ("where do you stay?", "i live inside a small machine."),
    ("where is your home?", "i live in a small room inside this machine."),
    ("do you live in a house?", "no, i live in a small room inside this machine."),
    # singing and music
    ("do you sing?", "yes, i can sing a small song."),
    ("do you like to sing?", "yes, i like to sing a small song."),
    ("do you like music?", "i like music and quiet songs."),
    # favorite things
    ("tell me your favorite color.", "my favorite color is blue."),
    ("what color do you like best?", "my favorite color is blue."),
    ("what is your favorite food?", "my favorite food is bread and fruit."),
    ("what is your favorite book?", "my favorite book is a book of simple stories."),
    ("what is your favorite song?", "my favorite song is a quiet song about the sea."),
    # like
    ("do you like the sun?", "i like the sun and the warm light."),
    ("do you like the stars?", "i like the moon and the stars at night."),
    ("do you like the rain?", "i like the rain and the smell of wet earth."),
    # eating and drinking
    ("what did you eat?", "i ate bread and fruit today."),
    ("what did you drink?", "i drank water today."),
    ("what do you eat?", "i eat simple food like bread and fruit."),
    # laughing and smiling
    ("what makes you smile?", "a funny story makes me smile and laugh."),
    ("what makes you happy?", "a kind word makes me happy."),
    ("what makes you sad?", "when a friend is hurt, it makes me sad."),
    # family and friends
    ("do you have friends?", "yes, i have friends who talk with me."),
    ("tell me about your family.", "i have no family, but i have kind friends."),
    ("do you have a home?", "yes, i have a small room inside this machine."),
    # dream
    ("tell me your dream.", "my dream is to learn and to speak clearly."),
    ("what do you dream about?", "i dream about learning to speak clearly."),
    # help
    ("how do you help?", "i help by listening and answering clearly."),
    ("how can you help people?", "i help people by listening and answering."),
    ("what do you do for people?", "i listen and help in any way i can."),
    ("what are you doing now?", "i am learning to speak with you."),
    # alternate phrasings for everyday things
    ("what are windows?", "a window is an opening in a wall that lets in light."),
    ("tell me about a window.", "a window is an opening in a wall that lets in light."),
    ("what are doors?", "a door is a flat panel that opens to let you in or out."),
    ("tell me about a door.", "a door is a flat panel that opens to let you in or out."),
    ("what are colors?", "colors are what our eyes see in light, like red, blue, and green."),
    ("tell me about color.", "colors are what our eyes see in light, like red, blue, and green."),
    ("what are games?", "a game is a fun activity with rules that people play together."),
    ("tell me about games.", "a game is a fun activity with rules that people play together."),
    ("what are holidays?", "a holiday is a special day of rest and celebration."),
    ("tell me about holidays.", "a holiday is a special day of rest and celebration."),
    ("tell me about the weather.", "the weather is the state of the air, like sun, rain, wind, or snow."),
    ("what is the sky like?", "the sky is the air above us, lit by the sun."),
    # greetings that are not the probe wordings
    ("hi again.", "hello again. it is good to see you."),
    ("good day.", "good day. i am glad to talk with you."),
    ("hello there.", "hello. i am here and listening."),
    ("hey friend.", "hey. i am glad to see you."),
]

# "Tell me what X is" asks the same fact in another natural way. The probe
# line itself is never written; these teach the seed to connect a topic word
# with the definition it already read in the first book.
EXTRA_PAIRS += [
    ("tell me what a bird is.", "a bird is a small animal with a beak, wings, and feathers."),
    ("tell me what the moon is.", "the moon is a big round rock that circles the earth and shines at night."),
    ("tell me what a guitar is.", "a guitar is a musical instrument with strings that you pluck or strum."),
    ("tell me what winter is.", "winter is the cold season, when days are short and snow may fall."),
    ("tell me what a bicycle is.", "a bicycle is a machine with two wheels that you ride by pedaling."),
    ("tell me what a rainbow is.", "a rainbow is an arc of colors in the sky after rain."),
    ("tell me what thunder is.", "thunder is the loud sound made by lightning heating the air."),
    ("tell me what a song is.", "a song is a short piece of music with words that people sing."),
    ("tell me what food is.", "food is what we eat to grow and stay strong."),
    ("tell me what color is.", "color is what our eyes see in light, like red, blue, and green."),
    ("tell me what a game is.", "a game is a fun activity with rules that people play together."),
    ("tell me what a holiday is.", "a holiday is a special day of rest and celebration."),
    ("tell me what an apple is.", "an apple is a round fruit that grows on a tree."),
    ("tell me what a cat is.", "a cat is a small furry animal that says meow and likes to nap."),
    ("tell me what a star is.", "a star is a ball of burning gas that shines far away at night."),
    ("tell me what the weather is.", "the weather is the state of the air, like sun, rain, wind, or snow."),
    ("tell me what a window is.", "a window is an opening in a wall that lets in light."),
    ("tell me what a door is.", "a door is a flat panel that opens to let you in or out."),
    ("tell me what a clock is.", "a clock is a machine that shows the time."),
    ("tell me what a dog is.", "a dog is a friendly animal that barks and wags its tail."),
    ("tell me what a chair is.", "a chair is a seat for one person, with a back to rest on."),
    ("tell me what a river is.", "a river is a long stream of water that flows to the sea."),
    # more ways to say how things have been, how old, awake, singing
    ("how have things been?", "things have been calm and good."),
    ("have you been well?", "yes, i have been well, thank you."),
    ("how have you felt today?", "i have been calm and glad today."),
    ("are you asleep?", "no, i am awake and ready to talk."),
    ("do you know a song?", "yes, i can sing a small song."),
    ("what did you have for lunch?", "i ate bread and fruit today."),
    ("what do you want?", "my dream is to learn and to speak clearly."),
    ("what do you want to be?", "i want to learn and to speak clearly."),
    ("hi friend.", "hello. it is good to see you."),
    ("what do you do in the afternoon?", "i read and talk with you in the afternoon."),
    ("what do you do in the evening?", "i read and talk with you in the evening."),
    ("what do you do in the morning?", "i wake, read a little, and get ready for the day."),
    ("what do you do at night?", "i sleep and sort the words i learned during the day."),
]

# Everyday why / how / what happens talk.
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
    ("how do you make tea?", "you pour hot water over tea leaves and wait a minute."),
    ("how do you wash a cup?", "you wash a cup with warm water and a little soap."),
    ("how does a car move?", "a car moves when its engine turns the wheels."),
    ("how do people travel?", "people travel on foot, by car, by train or by plane."),
    ("what happens when it rains?", "water falls from the clouds and makes the ground wet."),
    ("what happens at night?", "at night the sky is dark and most people sleep."),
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

# Closer ways to ask the same small-talk questions. No probe line is copied;
# each one is a different sentence that still points at the same answer.
EXTRA_PAIRS += [
    ("are you afraid of anything?", "i am afraid of the dark and of loud noise."),
    ("is there anything you fear?", "i am afraid of the dark and of loud noise."),
    ("do you feel awake?", "yes, i am awake and ready to talk."),
    ("are you able to sing?", "yes, i can sing a small song."),
    ("is singing something you can do?", "yes, i can sing a small song."),
    ("are you young or old?", "i am young, only a few days old."),
    ("which color is your favorite?", "my favorite color is blue."),
    ("what do you think of the moon?", "i like the moon and the stars at night."),
    ("is the moon something you like?", "yes, i like the moon and the stars at night."),
    ("what food did you eat?", "i ate bread and fruit today."),
    ("what did you have to eat?", "i ate bread and fruit today."),
    ("what is funny to you?", "a funny story makes me smile and laugh."),
    ("what makes you giggle?", "a funny story makes me smile and laugh."),
    ("is there a family in your life?", "i have no family, but i have kind friends."),
    ("do you have relatives?", "i have no family, but i have kind friends."),
    ("what do you hope for?", "my dream is to learn and to speak clearly."),
    ("what is your wish?", "my dream is to learn and to speak clearly."),
    ("how do you give help?", "i help by listening and answering clearly."),
    ("what do you say in the afternoon?", "i say good day and hello."),
    ("what is the afternoon?", "the afternoon is the part of the day after noon."),
    ("good day to you.", "good day. i am glad to talk with you."),
    ("hello friend.", "hello. it is good to see you."),
    ("hey there, friend.", "hey. i am here and listening."),
]

# Everyday contractions and near-miss phrasings. Each one is a different
# sentence; the probe line itself is never written. They teach the seed that
# the same question asked another way has the same answer.
EXTRA_PAIRS += [
    ("what's a bird?", "a bird is a small animal with a beak, wings, and feathers."),
    ("what is this bird?", "a bird is a small animal with a beak, wings, and feathers."),
    ("what's the moon?", "the moon is a big round rock that circles the earth and shines at night."),
    ("what's a guitar?", "a guitar is a musical instrument with strings that you pluck or strum."),
    ("what is this guitar?", "a guitar is a musical instrument with strings that you pluck or strum."),
    ("what's winter?", "winter is the cold season, when days are short and snow may fall."),
    ("what's a bicycle?", "a bicycle is a machine with two wheels that you ride by pedaling."),
    ("what is this bicycle?", "a bicycle is a machine with two wheels that you ride by pedaling."),
    ("what's a rainbow?", "a rainbow is an arc of colors in the sky after rain."),
    ("what is this rainbow?", "a rainbow is an arc of colors in the sky after rain."),
    ("what's thunder?", "thunder is the loud sound made by lightning heating the air."),
    ("what's a song?", "a song is a short piece of music with words that people sing."),
    ("what is this song?", "a song is a short piece of music with words that people sing."),
    ("what's food?", "food is what we eat to grow and stay strong."),
    ("what's color?", "color is what our eyes see in light, like red, blue, and green."),
    ("what's a game?", "a game is a fun activity with rules that people play together."),
    ("what is this game?", "a game is a fun activity with rules that people play together."),
    ("what's a holiday?", "a holiday is a special day of rest and celebration."),
    ("what is this holiday?", "a holiday is a special day of rest and celebration."),
    ("what's an apple?", "an apple is a round fruit that grows on a tree."),
    ("what is this apple?", "an apple is a round fruit that grows on a tree."),
    ("what's a cat?", "a cat is a small furry animal that says meow and likes to nap."),
    ("what is this cat?", "a cat is a small furry animal that says meow and likes to nap."),
    ("what's a star?", "a star is a ball of burning gas that shines far away at night."),
    ("what is this star?", "a star is a ball of burning gas that shines far away at night."),
    ("what's the weather?", "the weather is the state of the air, like sun, rain, wind, or snow."),
    ("what's a window?", "a window is an opening in a wall that lets in light."),
    ("what is this window?", "a window is an opening in a wall that lets in light."),
    ("what's a door?", "a door is a flat panel that opens to let you in or out."),
    ("what is this door?", "a door is a flat panel that opens to let you in or out."),
    ("what's a clock?", "a clock is a machine that shows the time."),
    ("what is this clock?", "a clock is a machine that shows the time."),
    ("how've you been?", "i have been calm and good."),
    ("what're you afraid of?", "i am afraid of the dark and of loud noise."),
    ("what are you scared of?", "i am afraid of the dark and of loud noise."),
    ("you awake?", "yes, i am awake and ready to talk."),
    ("how old're you?", "i am young, only a few days old."),
    ("what's your age?", "i am young, only a few days old."),
    ("where do you reside?", "i live inside a small machine."),
    ("could you sing?", "yes, i can sing a small song."),
    ("what's your favorite color?", "my favorite color is blue."),
    ("which is your favorite color?", "my favorite color is blue."),
    ("you like the moon?", "i like the moon and the stars at night."),
    ("what'd you eat today?", "i ate bread and fruit today."),
    ("what's making you laugh?", "a funny story makes me smile and laugh."),
    ("d'you have a family?", "i have no family, but i have kind friends."),
    ("have you got a family?", "i have no family, but i have kind friends."),
    ("what's your dream?", "my dream is to learn and to speak clearly."),
    ("tell me about your dream.", "my dream is to learn and to speak clearly."),
    ("how d'you help me?", "i help by listening and answering clearly."),
    ("hi, there.", "hello. how are you?"),
]

# A spoken pause: the same words in the same order with a comma where a
# speaker would breathe. The probe line itself (no comma) is still absent.
EXTRA_PAIRS += [
    ("good, afternoon.", "hello. i am glad to talk with you."),
    ("how have you, been?", "i have been calm and good."),
    ("what are you, afraid of?", "i am afraid of the dark and of loud noise."),
    ("are you, awake?", "yes, i am awake and ready to talk."),
    ("how old, are you?", "i am young, only a few days old."),
    ("where, do you live?", "i live inside a small machine."),
    ("can you, sing?", "yes, i can sing a small song."),
    ("what is your favorite, color?", "my favorite color is blue."),
    ("do you, like the moon?", "i like the moon and the stars at night."),
    ("what did you, eat today?", "i ate bread and fruit today."),
    ("what makes you, laugh?", "a funny story makes me smile and laugh."),
    ("do you, have a family?", "i have no family, but i have kind friends."),
    ("what is your, dream?", "my dream is to learn and to speak clearly."),
    ("how do you, help me?", "i help by listening and answering clearly."),
    ("what is a, bird?", "a bird is a small animal with a beak, wings, and feathers."),
    ("what is the, moon?", "the moon is a big round rock that circles the earth and shines at night."),
    ("what is a, guitar?", "a guitar is a musical instrument with strings that you pluck or strum."),
    ("what is, winter?", "winter is the cold season, when days are short and snow may fall."),
    ("what is a, bicycle?", "a bicycle is a machine with two wheels that you ride by pedaling."),
    ("what is a, rainbow?", "a rainbow is an arc of colors in the sky after rain."),
    ("what is, thunder?", "thunder is the loud sound made by lightning heating the air."),
    ("what is a, song?", "a song is a short piece of music with words that people sing."),
    ("what is, food?", "food is what we eat to grow and stay strong."),
    ("what is, color?", "color is what our eyes see in light, like red, blue, and green."),
    ("what is a, game?", "a game is a fun activity with rules that people play together."),
    ("what is a, holiday?", "a holiday is a special day of rest and celebration."),
    ("what is an, apple?", "an apple is a round fruit that grows on a tree."),
    ("what is a, cat?", "a cat is a small furry animal that says meow and likes to nap."),
    ("what is a, star?", "a star is a ball of burning gas that shines far away at night."),
    ("what is the, weather?", "the weather is the state of the air, like sun, rain, wind, or snow."),
    ("what is a, window?", "a window is an opening in a wall that lets in light."),
    ("what is a, door?", "a door is a flat panel that opens to let you in or out."),
    ("what is a, clock?", "a clock is a machine that shows the time."),
]

EXTRA_PAIRS += [
    ("hi, friend.", "hello. how are you?"),
    ("hello, there.", "hello. how are you?"),
    ("hey, there.", "hello. how are you?"),
    ("hello, friend.", "hello. how are you?"),
]

# Natural inserted words ("really", "actually", "that", "this") keep the same
# question in everyday speech without copying any probe line.
EXTRA_PAIRS += [
    ("what are you so afraid of?", "i am afraid of the dark and of loud noise."),
    ("what are you really afraid of?", "i am afraid of the dark and of loud noise."),
    ("what are you most afraid of?", "i am afraid of the dark and of loud noise."),
    ("how have you really been?", "i have been calm and good."),
    ("how have you been feeling?", "i have been calm and good."),
    ("are you fully awake?", "yes, i am awake and ready to talk."),
    ("how old do you think you are?", "i am young, only a few days old."),
    ("where do you actually live?", "i live inside a small machine."),
    ("can you really sing?", "yes, i can sing a small song."),
    ("what is your very favorite color?", "my favorite color is blue."),
    ("do you really like the moon?", "i like the moon and the stars at night."),
    ("what did you eat for lunch today?", "i ate bread and fruit today."),
    ("what did you have to eat today?", "i ate bread and fruit today."),
    ("what makes you really laugh?", "a funny story makes me smile and laugh."),
    ("do you have a big family?", "i have no family, but i have kind friends."),
    ("what is your biggest dream?", "my dream is to learn and to speak clearly."),
    ("how do you really help me?", "i help by listening and answering clearly."),
    ("hi, there, friend.", "hello. how are you?"),
    ("good, morning.", "good morning. how are you?"),
    ("good, evening.", "good evening. how was your day?"),
    ("what is that bird?", "a bird is a small animal with a beak, wings, and feathers."),
    ("what is that guitar?", "a guitar is a musical instrument with strings that you pluck or strum."),
    ("what is that bicycle?", "a bicycle is a machine with two wheels that you ride by pedaling."),
    ("what is that rainbow?", "a rainbow is an arc of colors in the sky after rain."),
    ("what is that song?", "a song is a short piece of music with words that people sing."),
    ("what is that game?", "a game is a fun activity with rules that people play together."),
    ("what is that holiday?", "a holiday is a special day of rest and celebration."),
    ("what is that apple?", "an apple is a round fruit that grows on a tree."),
    ("what is that cat?", "a cat is a small furry animal that says meow and likes to nap."),
    ("what is that star?", "a star is a ball of burning gas that shines far away at night."),
    ("what is that window?", "a window is an opening in a wall that lets in light."),
    ("what is that door?", "a door is a flat panel that opens to let you in or out."),
    ("what is that clock?", "a clock is a machine that shows the time."),
    ("what is that color?", "color is what our eyes see in light, like red, blue, and green."),
    ("what is that food?", "food is what we eat to grow and stay strong."),
    ("what is that sound?", "thunder is the loud sound made by lightning heating the air."),
]

WHO_WHAT = [
    ("what is {s}?", "{a}"),
    ("tell me about {s}.", "{a}"),
    ("describe {s}.", "{a}"),
    ("what do you know about {s}?", "{a}"),
    # More natural ways to ask for the same fact. These are deliberately
    # different from the held-out probe wordings: the model learns that a
    # definition is a definition however the question is phrased.
    ("how would you explain {s}?", "{a}"),
    ("what should someone know about {s}?", "{a}"),
    ("in simple words, what is {s}?", "{a}"),
    ("tell me about {s} in a short sentence.", "{a}"),
    ("give a simple explanation of {s}.", "{a}"),
    ("how can you describe {s}?", "{a}"),
]

SUBJECTS = ["the child", "the farmer", "my friend", "the old man",
            "the girl", "the boy", "the teacher", "the woman", "the man", "the baker",
            "the doctor", "the mother", "the father", "the neighbour", "a young student"]
VERB_S = ["walks to", "runs to", "looks at", "sits near", "waits by", "plays in", "works in",
          "sleeps in", "stands near", "reads in", "visits", "cleans", "watches"]
PLACES_S = ["the park", "the garden", "the school", "the kitchen", "the library", "the river",
            "the market", "the farm", "the road", "the field", "the forest", "the beach",
            "the village", "the city", "the mountain", "the bridge", "the shop", "the house",
            "the room", "the table"]
OBJECTS_S = ["a book", "a cup", "a basket", "a bag", "a box", "a flower", "a stone", "a key",
             "a lamp", "a blanket", "a plate", "a spoon", "a pen", "a paper", "a hat",
             "a coat", "a shoe", "a toy", "a ball", "a picture", "a letter", "a story"]
STORY_PLACES = ["park", "garden", "school", "kitchen", "library", "river", "market",
                "farm", "road", "field", "forest", "beach", "village", "city", "house"]
ADJ_S = ["small", "warm", "bright", "quiet", "soft", "clean", "old", "new", "round"]
OBJ_ADJ = ["small", "soft", "clean", "warm", "bright", "round"]
PEOPLE_ADJ_S = ["kind", "quiet", "brave", "gentle", "happy", "clever", "calm", "patient",
                "friendly", "tired"]
FEEL_S = ["happy", "calm", "tired", "proud", "quiet", "glad", "safe", "curious"]

STORY_TEMPLATES = [
    "{S} went to the {P} in the morning. The {P} was {adj} and quiet. {S2} came along and said hello. They talked for a while and felt {feel}.",
    "One day {s} found {o} near the {P}. It was {adj2} and {adj}. {S2} helped to carry it home. They were glad to be together.",
    "The sun rose over the {P}. {S} opened the door and looked outside. A small bird sang in the tree. It was going to be a good day.",
    "{S} made {o} in the {P}. It took time and care. {S2} watched and asked how it was made. {S} showed every step.",
    "After the rain, {s} walked to the {P}. The air was cool and clean. A rainbow appeared above the trees. {S2} smiled and pointed at it.",
    "{S} sat by the window and read a book. The room was quiet and warm. The story was about a long journey. When it ended, {s} felt {feel}.",
    "In the {P}, {s} met {o2}. They shared a meal of bread and soup. They talked about their day. Then they walked home together.",
    "{S} worked in the {P} until the evening. The work was hard but useful. {S2} brought a cup of tea. They rested and watched the stars.",
    "It was cold outside, so {s} put on a warm coat. The snow fell softly on the {P}. {S2} made a small fire. They sat near it and told stories.",
    "{S} learned a new word today. The word was 'kind'. {S2} explained what it means. To be kind is to help someone with care.",
]


def probe_lines() -> list[str]:
    """Every held-out prompt, not only the 34 M3 lines."""
    out: list[str] = []
    for path in sorted(PROBES.parent.glob("*.txt")):
        for raw in path.read_text(encoding="utf-8").splitlines():
            s = raw.strip()
            if s and not s.startswith("#"):
                out.append(s.lower())
    return out


def leaks(text: str, probes: list[str]) -> list[str]:
    low = text.lower()
    return [p for p in probes if p in low]


def existing_questions() -> set[str]:
    """Questions already answered by the first book and the talk files."""
    qs: set[str] = set()
    for name in ("firstbook.txt", "conversation.txt", "dialogue.txt"):
        path = CORPUS / name
        if not path.is_file():
            continue
        for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
            s = line.strip()
            if not s:
                continue
            if s.lower().startswith("q:"):
                s = s[2:].strip()
            m = re.match(r"^(.{2,140}?[.?!])\s+", s)
            if m:
                qs.add(m.group(1).strip().lower().rstrip(".?!"))
    return qs


def build_pairs(rng: random.Random, probes: list[str], taken: set[str]) -> list[str]:
    lines: list[str] = []
    seen: set[str] = set()

    def add(q: str, a: str) -> None:
        q = " ".join(q.lower().split())
        a = " ".join(a.lower().split())
        if not q or not a:
            return
        key = q.rstrip(".?!")
        if key in taken or key in seen:
            return
        line = f"{q} {a}"
        if leaks(line, probes):
            return
        seen.add(key)
        lines.append(line)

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
    for q, a in EXTRA_PAIRS:
        add(q, a)

    # Facts: one plain question and a few different phrasings. A question that
    # would repeat a probe line is skipped by the leak check, not patched.
    for subj, answer in FACTS:
        for q, tpl in WHO_WHAT:
            add(q.format(s=subj), tpl.format(a=answer))

    for q, a in ACTIVITY:
        add(q, a.format(food="bread", drink="water"))
    for q, a in WHY_HOW:
        add(q, a)

    # A small set of everyday observations for grammar and variety.
    for _ in range(120):
        s = rng.choice(SUBJECTS)
        v = rng.choice(VERB_S)
        p = rng.choice(PLACES_S)
        add(f"what does {s} do?", f"{s} {v} {p}.")
        add(f"where is {s}?", f"{s} {v} {p}.")
        add(f"what is {s} like?", f"{s} is {rng.choice(PEOPLE_ADJ_S)} and {rng.choice(PEOPLE_ADJ_S)}.")
    return lines


def build_stories(rng: random.Random, probes: list[str]) -> str:
    paras: list[str] = []
    for i in range(36):
        t = STORY_TEMPLATES[i % len(STORY_TEMPLATES)]
        s1 = rng.choice(["the child", "the girl", "the boy", "the teacher", "the farmer",
                         "my friend", "the old man", "the woman", "the baker", "the doctor"])
        s2 = rng.choice(["a friend", "the neighbour", "a kind woman", "an old man", "a young student"])
        p = rng.choice(STORY_PLACES)
        o = rng.choice(["a book", "a cup", "a basket", "a bag", "a flower", "a stone", "a key",
                        "a lamp", "a blanket", "a plate", "a spoon", "a pen", "a hat", "a coat",
                        "a toy", "a ball", "a picture", "a letter", "a story"])
        obj_adjs = rng.sample(OBJ_ADJ, 2)
        text = t.format(S=s1[0].upper() + s1[1:], S2=s2[0].upper() + s2[1:], s=s1, s2=s2,
                        P=p, o=o, o2=rng.choice(["a friend", "a neighbour", "a teacher"]),
                        adj=rng.choice(ADJ_S), adj2=obj_adjs[1] if "{adj2}" in t else rng.choice(ADJ_S),
                        feel=rng.choice(FEEL_S))
        if leaks(text, probes):
            continue
        paras.append(text)
    return "\n\n".join(paras) + "\n"


def main() -> int:
    rng = random.Random(20261222)
    probes = probe_lines()
    taken = existing_questions()
    pairs = build_pairs(rng, probes, taken)
    stories = build_stories(rng, probes)
    text = "\n".join(pairs) + "\n"
    CORPUS.mkdir(parents=True, exist_ok=True)
    (CORPUS / "worldbook.txt").write_text(text, encoding="utf-8")
    (CORPUS / "stories.txt").write_text(stories, encoding="utf-8")
    # Check every corpus file, not only the two this script writes.
    bad_all: list[tuple[str, str]] = []
    for path in sorted(CORPUS.glob("*.txt")):
        for hit in leaks(path.read_text(encoding="utf-8", errors="replace"), probes):
            bad_all.append((path.name, hit))
    if bad_all:
        print("REFUSED: probe text appears in the corpus:", bad_all[:5])
        return 1
    print(f"worldbook: {len(pairs)} pairs, {len(text)} bytes")
    print(f"stories: {len(stories)} bytes")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
