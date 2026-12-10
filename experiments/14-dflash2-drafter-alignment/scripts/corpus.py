"""Build the training and validation manifest and audit the frozen test prompts."""

from collections import Counter
import json
from pathlib import Path
import random
import re
import sys
import unicodedata

from host import save

SCENES = """A district library plans to lend musical instruments as well as books.
Two potters use the same glaze but cool their kilns at different rates.
A hilltop village wants to preserve the night sky when it replaces its streetlights.
A museum stores its oldest maps flat while visitors ask to handle the originals.
A choir shares a rehearsal hall with dancers who need a different floor.
An amateur astronomer must decide whether to buy a bigger mirror or travel to darker skies.
A neighborhood bakery discards unsold loaves and sells out of rolls before lunch.
A watchmaker receives a clock that loses time only in a cold room.
A geography class compares a globe with a rectangular world map.
The last reel of a silent film survives without its title cards.
A tram stop needs a sign that riders can read through fog.
A school garden uses rain barrels and must survive a long summer break.
Two translators disagree over a joke that relies on the sound of a word.
A lighthouse museum owns three conflicting accounts of the same storm.
An archivist finds a box of postcards sorted by color instead of date.
A traveling orchestra must rehearse in a hall with a long echo.
The ferry timetable leaves island commuters stranded after evening classes.
A basket maker tests two reed varieties that bend differently when wet.
A school invites children to design a playground that welcomes wheelchair users.
A climbing gym labels routes with colors that some visitors cannot distinguish.
An orchard records the first blossom every spring but changes observers twice.
A photographer must choose between freezing movement and showing motion blur.
A miller restores a water wheel with a short and irregular stream.
A town wants to move its weekend market under an old railway canopy.
Railway enthusiasts compare restoring a locomotive with preserving its original paint.
A new edition of a dictionary must decide when regional words merit an entry.
A film club programs a silent comedy for an audience that usually watches thrillers.
A family sorts inherited recipes whose ingredient quantities use teacups and handfuls.
A radio producer must explain a visual art exhibit with sound alone.
A carpenter compares solid timber and plywood for a portable stage.
A tenant notices that the shadow on the courtyard wall moves each month.
A concert venue wants listeners in the back row to hear spoken words clearly.
An aquarium guide explains why a fish tank seems shallower from above.
A park volunteer counts visitors at one entrance while a second gate stays open.
A pair of beginner weavers try to copy a pattern from a worn scarf.
An editor wants a tactile edition of a children's atlas.
A bus operator tests request stops on a rural circular route.
A ceramics teacher wants students to separate surface texture from color.
A bookbinder has a torn family album whose pages cannot lie flat.
A kite maker changes the tail length ahead of a windy festival.
A rural cinema loses power just as an audience arrives for a matinee.
Two shopkeepers share a delivery bicycle but need it at the same hour.
A theater troupe can carry only one suitcase of props on tour.
A composer translates a short poem into a melody without using its words.
A nature trail crosses a marsh that floods briefly each spring.
A local newspaper must choose which neighborhood names to print on its map.
Three friends try to keep score in a board game after its rules go missing.
A seamstress fits an old dress pattern to modern fabric with a different stretch.
A family wants to keep the story of an heirloom after it leaves the house.
A science club watches a pendulum and records each swing by hand.
A harbor displays a tide chart on a board that visitors often misread.
An outdoor book fair expects sunshine in the morning and showers after lunch.
A campground manager chooses between fixed pitches and movable picnic tables.
A coffee roaster tests two batches with the same beans and different roast times.
A group of runners tries to compare routes with equal length and different hills.
A bicycle designer must choose between a folding frame and wider luggage racks.
A geology teacher finds rounded pebbles far from the nearest stream.
A dance teacher adapts a partner routine for an odd number of students.
A storyteller wants listeners to recognize three characters without their names.
A lunch club tests whether smaller plates change how much food people waste.
A gallery labels works in two languages on a wall with little space.
A gardener compares shallow daily watering with a deep weekly soak.
A station clock shows local solar noon while the timetable uses civil time.
A reader listens to the same article at several playback speeds.
A paper conservator compares two ways to display a fragile folded fan.
A survey asks commuters about travel times only on a sunny Tuesday.
A rehearsal pianist wants to signal changes to a singer without speaking.
A coach wants to explain a relay handoff to people who never saw a race.
A planetarium needs a tactile way to show the phases of the moon.
A market stall offers reusable containers that customers can return next week.""".splitlines()

CHAT_TASKS = [
    "Explain the situation to a curious beginner. Develop a concrete example and trace the consequences of two different choices.",
    "Write a short scene in which a detail changes a character's first impression. Use dialogue, physical action and a clear ending.",
    "Stage a conversation between two people who disagree. Let each make a fair point, revise an assumption and reach a practical compromise.",
    "Compare two workable approaches. Give each a realistic trial, a reason it could succeed and an observation that would count against it.",
    "Prepare a detailed question and answer feature. Connect the physical or social details to a practical decision, and close with one unresolved question.",
]

DATASETS = """parcel weights in kilograms|2 3 8 2 5 9
minutes late for library returns|0 4 6 4 8 10
tiles required for mosaic sections|4 9 12 16 6 3
distances between trail markers|8 6 9 4 10 7
drum beats in successive bars|4 4 3 5 4 7
pages copied in an archive shift|12 14 8 9 11 15
orchard baskets filled each hour|3 6 2 8 5 7
chairs booked for workshop tables|6 5 8 2 3 8
lap times for a miniature train|24 27 22 29 26 25
ribbon lengths at a craft stall|18 10 14 7 25 16
rehearsal breaks in minutes|5 7 4 8 3 6
sand scoops in play buckets|5 4 3 2 6 1
envelopes delivered on six rounds|8 12 7 6 15 9
lit windows on successive floors|3 2 7 8 1 4
board game scores after six turns|1 3 9 4 8 5
wheelbarrow loads from garden beds|2 4 1 6 3 5
tickets sold at matinee performances|31 25 40 33 28 35
fabric bolts measured in meters|7 3 8 2 5 4
counts of spelling corrections per page|0 2 1 4 0 3
notes in six musical phrases|7 8 3 9 5 6
bookmarks printed by each class|23 18 21 26 19 16
shelf widths measured in inches|12 18 24 16 20 14
elevator stops during six trips|3 6 1 2 5 4
minutes spent sorting photographs|7 11 8 13 10 6
origami folds in six designs|6 12 8 15 9 5
postcard counts by destination|8 5 3 9 6 2
paired socks in six drawers|4 9 6 3 7 5
puzzle pieces of six colors|12 15 13 16 14 11
tram arrivals in quarter hours|4 3 2 5 3 4
rental paddles at six boathouses|8 5 10 3 7 6""".splitlines()

DATA_TASKS = [
    "Write readable Python to identify the longest consecutive interval whose sum stays within half the overall total. Trace the example and justify how ties work.",
    "Present a valid JSON object with the raw observations, sorted observations, median, range, and cumulative totals. Include an array of explanatory notes and boundary cases.",
    "Compute the mean, median, and absolute deviations. Show intermediate arithmetic and explain what happens to each summary if the largest measurement doubles.",
    "Design pseudocode for a streaming summary with a count, total, and two largest distinct values. Walk through each update and discuss a one-value input.",
    "Divide these observations in order between two workers with one cut. Minimize the larger total. Compare every possible cut and explain how you verify optimality.",
]
VALID = """Describe a bicycle wheel as seen by a passenger whose train has just begun to move.
How could a costume designer suggest four seasons with a single coat on a small stage?
Debate the merits of a pocket notebook and a wall calendar for an apprentice.
Compose a conversation in which a retired sailor teaches a child to fold a paper boat.
Why does a spoonful of cocoa initially float on hot milk, and which small experiments might distinguish explanations?
A village borrows a giant tapestry for one weekend. Draft a plan for telling its story to visitors of different ages.
Give an account of the first evening at a newly opened observatory from a caretaker's point of view.
Contrast two ways a piano teacher might help a musician memorize a difficult passage.
Describe a morning on a narrowboat using details of sound, direction and distance.
Explain how to compare the accuracy of two rain gauges with different openings.
Someone hears a recording of their own voice for the first time. Explain their surprise with an everyday demonstration.
Invent a dialogue about whether a footpath should keep its old names after the river moves.
Show how two narrators might tell the same story about a missing blue umbrella.
Explain the apparent pause when a playground swing reaches its highest point.
Describe a printmaker selecting paper for a detailed black and white engraving.
Give a beginner a practical lesson on reading the scale of a topographic map.
Two classmates take turns filming a model train. Discuss continuity, timing and perspective.
Create an exhibition label and an audio guide for a tiny brass telescope.
Discuss what someone can learn by tracing the outline of a leaf without looking at the pencil.
Explain what the layers in a handmade sheet of marbled paper can tell an observer.
Tell the story of a wooden button as it passes through three households.
Compare a physical metronome with a flashing light for a drummer whose band rehearses outdoors.
Calculate the exact balance after five equal payments of 17 against a starting debt of 113. Include an alternative repayment schedule.
Write a Python parser for semicolon-delimited color names that permits doubled quotation marks inside quoted fields. Work through a test input.
Construct JSON for a reading circle with three meetings, attendance lists and optional book notes. Explain each relationship within the JSON.
How many distinct three-letter arrangements use letters from T, T, L and O? Organize the count by repeated letters.
Design a small algorithm for finding the first missing seat number in an unsorted sequence. Demonstrate it on eight seats.
Work out the rectangular dimensions with integral sides for a quilt whose area is  ninety square units, and compare the perimeters.
Normalize a nested inventory into a JSON array of shelf records with stable IDs. Include two examples and describe how null quantities travel.
Give a proof that the sum of the first n odd integers is a square, first geometrically and then algebraically.
Write Python that merges touching calendar intervals. Discuss an empty schedule and an interval contained inside a longer appointment.
Compare two methods for estimating how many whole sheets remain on a roll from the outer radius and core diameter.""".splitlines()


FOLLOWUP = {
    "train": "Develop another worked example. Explain the intermediate choices and describe what each one changes.",
    "val": "Explore a second case in detail, with an alternative ending and specific observations.",
}


def words(text):
    return re.findall(r"[^\W_]+", unicodedata.normalize("NFKC", text).casefold())


def fingerprints(text):
    tokens = words(text)
    return tuple(tokens), set(zip(*(tokens[i:] for i in range(5))))


def manifest(run):
    old = (run / "baseline_dual_target.json").resolve().parent
    held = json.loads((old / "stock-base.json").read_text())["prompts"]
    assert [(r["suite"], r["workload"]) for r in held] == [
        (r["suite"], r["workload"])
        for r in json.loads((old / "stock-uncensored.json").read_text())["prompts"]
    ]
    assert len(held) == 12
    training = [("chat", f"{scene} {task}") for scene in SCENES for task in CHAT_TASKS]
    for data in DATASETS:
        name, numbers = data.split("|")
        training.extend(
            ("anchor", f"The six observations are {name}: {numbers}. {task}")
            for task in DATA_TASKS
        )
    assert Counter(k for k, _ in training) == {"chat": 350, "anchor": 150}
    validation = [("chat" if i < 22 else "anchor", p) for i, p in enumerate(VALID)]
    assert len(validation) == 32
    rng = random.Random(1403)
    rows = []
    for split, items, nbase in [("train", training, 380), ("val", validation, 24)]:
        rng.shuffle(items)
        targets = ["base"] * nbase + ["uncensored"] * (len(items) - nbase)
        rng.shuffle(targets)
        for i, ((category, prompt), target) in enumerate(
            zip(items, targets, strict=True)
        ):
            rows.append(
                dict(
                    id=f"{split}-{i:03}",
                    split=split,
                    target=target,
                    category=category,
                    prompt=prompt,
                    temperature=(
                        [0.0, 0.8, 1.0][i % 3] if split == "train" else float(i % 2)
                    ),
                    channel=("natural" if i % 4 in (1, 2) else "visible"),
                    budget=rng.randint(350, 445),
                    seed=1403000 + len(rows),
                )
            )
    tests = [fingerprints(" ".join(m["content"] for m in r["messages"])) for r in held]
    audit = []
    for split, prompt in FOLLOWUP.items():
        text, grams = fingerprints(prompt)
        assert not any(text == t or grams & g for t, g in tests)
        other = "val" if split == "train" else "train"
        assert not any(
            grams & fingerprints(r["prompt"])[1] for r in rows if r["split"] == other
        )
    assert not fingerprints(FOLLOWUP["train"])[1] & fingerprints(FOLLOWUP["val"])[1]
    for split in ("val", "train"):
        group = [fingerprints(r["prompt"]) for r in rows if r["split"] == split]
        assert len(set(v[0] for v in group)) == len(group)
        for r, (tokens, grams) in zip(held, tests, strict=True):
            exact = sum(x == tokens for x, _ in group)
            collisions = sum(bool(g & grams) for _, g in group)
            audit.append(
                dict(
                    split=split,
                    suite=r["suite"],
                    name=r["workload"],
                    exact=exact,
                    word_5gram=collisions,
                )
            )
            assert exact == collisions == 0, audit[-1]
    from tokenizers import Tokenizer
    from integrity import PINS

    name, rev = PINS["base"]
    path = (
        Path.home()
        / ".cache/huggingface/hub"
        / ("models--" + name)
        / "snapshots"
        / rev
        / "tokenizer.json"
    )
    tok = Tokenizer.from_file(str(path))

    def bpe(text):
        seq = tok.encode(text, add_special_tokens=False).ids
        return set(zip(*(seq[i:] for i in range(5))))

    tokens_by_split = {
        split: [bpe(r["prompt"]) for r in rows if r["split"] == split]
        + [bpe(FOLLOWUP[split])]
        for split in ("train", "val")
    }
    for entry in audit:
        case = next(
            q
            for q in held
            if (q["suite"], q["workload"]) == (entry["suite"], entry["name"])
        )
        test = bpe(" ".join(m["content"] for m in case["messages"]))
        entry["token_5gram"] = sum(
            bool(c & test) for c in tokens_by_split[entry["split"]]
        )
        assert entry["token_5gram"] == 0
    val = [fingerprints(r["prompt"]) for r in rows if r["split"] == "val"]
    train = [fingerprints(r["prompt"]) for r in rows if r["split"] == "train"]
    assert not any(x == y or a & b for x, a in train for y, b in val)
    save(
        run / "corpus_manifest.json",
        dict(
            rows=rows,
            followup=FOLLOWUP,
            heldout_audit=audit,
            train_val_exact=0,
            train_val_word_5gram=0,
            normalization="Unicode NFKC, casefold, contiguous words without punctuation or role markers.",
            baseline="../20261207T105929Z-exp14/baseline_dual_target.json",
        ),
    )


if __name__ == "__main__":
    manifest(Path(sys.argv[1]))
