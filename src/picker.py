from .exercises import Exercise
from .objects import make_object

ITEMS = [("cup", "Mug", .17), ("bottle", "Bottle", .31), ("cell phone", "Phone", .23), ("notebook", "Notebook", .21),
         ("apple", "Apple", .14), ("ball", "Ball", .14), ("can", "Can", .18), ("bowl", "Bowl", .11)]


class Picker:
    """The sliding row of objects opened with a V sign."""

    def __init__(self):
        self.open = False
        self.index = 0
        self._turn = 0

    def show(self):
        self.open = True

    def close(self):
        self.open = False

    def step(self, by):
        self.index = (self.index + by) % len(ITEMS)

    def choose(self):
        """Returns the exercise and table layout for the highlighted object, goal sides taking turns."""
        self.open = False
        item, title, height = ITEMS[self.index]
        right = self._turn % 2 == 0
        self._turn += 1
        start, goal = (.33, .74) if right else (.67, .26)
        exercise = Exercise(f"Take the {title.lower()} to the goal", item, (goal, .89),
                            "on the right" if right else "on the left")
        return exercise, [make_object(-1, item, start, .90, height)]
