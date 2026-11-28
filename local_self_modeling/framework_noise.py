"""Local measurement frames with explicit substitution and erasure budgets."""

from dataclasses import dataclass

from .framework import BITS, BodyEpisode


FRAME_SIZE = 4
ACQUISITION_SIZE = 2 * FRAME_SIZE


@dataclass(frozen=True)
class Faults:
    flip: int = -1
    erase: int = -1

    def __post_init__(self):
        if any(type(position) is not int or not -1 <= position < ACQUISITION_SIZE
               for position in (self.flip, self.erase)):
            raise ValueError("unrecognized acquisition position")
        if self.flip != -1 and self.flip == self.erase:
            raise ValueError("a position cannot be flipped and erased")

    def deliver(self, position, raw):
        return None if position == self.erase else raw ^ (position == self.flip)


class UnresolvedFrame(ValueError):
    """The visible samples do not certify either bit."""


class SampleFrame:
    """Only tagged samples and the allowed error bound reach the decoder."""

    def __init__(self, size=FRAME_SIZE):
        self.size = size
        self.samples = {}
        self.zeros = self.ones = self.erasures = 0

    def receive(self, slot, symbol):
        if type(slot) is not int or not 0 <= slot < self.size or slot in self.samples:
            raise ValueError("invalid or duplicate sample position")
        if symbol is not None and (type(symbol) is not int or symbol not in BITS):
            raise ValueError("invalid measurement symbol")
        self.samples[slot] = symbol
        self.zeros += symbol == 0
        self.ones += symbol == 1
        self.erasures += symbol is None

    def close(self):
        if len(self.samples) != self.size:
            raise ValueError("incomplete observation frame")
        if self.erasures > 1:
            raise ValueError("too many visible erasures")
        possibilities = [bit for bit, disagreements in enumerate((self.ones, self.zeros))
                         if disagreements <= 1]
        if len(possibilities) != 1:
            raise UnresolvedFrame("observation frame does not determine a unique bit")
        return possibilities[0]


class RedundantEpisode(BodyEpisode):
    samples_per_pulse = FRAME_SIZE

    def __init__(self, profile, context, fault):
        super().__init__(profile, context)
        self.fault = fault
        self.frames = []
        self.erasures = 0

    def _read_phase(self, socket, phase):
        # Each raw input comes from a separate actuation, before local decoding.
        measure = super()._read_phase
        visible = tuple(self.fault.deliver(phase * FRAME_SIZE + slot, measure(socket, phase))
                        for slot in range(FRAME_SIZE))
        frame = SampleFrame()
        for slot in reversed(range(FRAME_SIZE)):
            frame.receive(slot, visible[slot])
        if self.erasures + frame.erasures > 1:
            raise ValueError("too many erasures for one acquisition")
        bit = frame.close()
        self.erasures += frame.erasures
        self.frames.append(visible)
        return bit

@dataclass(frozen=True)
class RedundantFactory:
    fault: Faults
    samples_per_pulse = FRAME_SIZE

    def __call__(self, profile, context):
        return RedundantEpisode(profile, context, self.fault)
