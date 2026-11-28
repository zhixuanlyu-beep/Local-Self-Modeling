"""Check that bounded faults refine the whole clean formation framework."""

import gzip
from hashlib import sha256
from itertools import permutations, product
from pathlib import Path

from . import framework_reference as reference
from .evidence import check_replay
from .framework import BITS, CAPACITY, deploy, try_candidate
from .framework_noise import ACQUISITION_SIZE, FRAME_SIZE, Faults, RedundantEpisode, RedundantFactory, SampleFrame
from .framework_study import accepted, archive_lines, formation, reference_formation
from .validation import canonical_json, read_json


PLAN = Path(__file__).resolve().parents[1] / "experiments" / "framework-noise.json"


def inputs(path):
    original = path.read_bytes()
    specification = PLAN.read_bytes()
    plan = read_json(specification)
    digest = sha256(original).hexdigest()
    check_replay(digest, plan["baseline_archive_sha256"], "pinned reliable framework archive")
    return read_json(gzip.decompress(original)), plan, {
        "plan_sha256": sha256(specification).hexdigest(), "baseline_sha256": digest,
    }


def placements(length):
    return [(flip, erase) for flip, erase in product(range(-1, length), repeat=2)
            if flip < 0 or flip != erase]


class EvidenceDigest:
    def __init__(self):
        self.digest = sha256()
        self.count = 0

    def record(self, value):
        self.digest.update(canonical_json(value) + b"\n")
        self.count += 1

    def summary(self):
        return {"cases": self.count, "sha256": self.digest.hexdigest()}


def reference_word(bits, flip, erase):
    word = list(bits)
    if flip >= 0:
        word[flip] = 1 - word[flip]
    if erase >= 0:
        word[erase] = None
    return word


def frames(*, execute):
    results = EvidenceDigest()
    for bit, (flip, erase), order in product(BITS, placements(FRAME_SIZE), permutations(range(FRAME_SIZE))):
        word = reference_word([bit] * FRAME_SIZE, flip, erase)
        recovered = bit
        if execute:
            frame = SampleFrame()
            for slot in order:
                frame.receive(slot, word[slot])
            recovered = frame.close()
            check_replay(recovered, bit, "four-sample frame under every delivery order")
        results.record([bit, flip, erase, order, word, recovered])
    return results.summary()


def sensor_matrix(profiles, faults, *, execute):
    results = EvidenceDigest()
    for profile, socket, world, (flip, erase) in product(profiles, range(4), product(BITS, repeat=2), faults):
        case = (*world, 0, 0)
        _, history = reference.course(profile, socket * 4096, case)
        pulses = [row["sample"] for row in history]
        word = reference_word([sample for sample in pulses for _ in range(FRAME_SIZE)], flip, erase)
        if execute:
            episode = RedundantEpisode(profile, case, Faults(flip, erase))
            recovered = [episode.pulse(socket) for _ in BITS]
            check_replay(recovered, pulses, "physical sensor refinement")
            check_replay([symbol for frame in episode.frames for symbol in frame], word, "measurement faults")
        results.record([profile, socket, world, flip, erase, word, pulses])
    return results.summary()


def census_and_seeds(baseline, plan, faults, *, execute):
    profiles = {}
    tries = EvidenceDigest()
    for number, profile in enumerate(plan["profiles"]):
        reliable = baseline["profiles"][profile]
        rows = reliable["candidate_receipts"]
        for index in range(CAPACITY):
            flip, erase = faults[(index + number) % len(faults)]
            if execute:
                factory = RedundantFactory(Faults(flip, erase))
                row, _ = try_candidate(profile, index, episode_factory=factory)
            else:
                row, _ = reference.evaluate(profile, index)
            check_replay(row, rows[index], f"{profile} candidate {index} under acquisition faults")
            tries.record([profile, flip, erase, row])
        retained = accepted(rows)
        atlas = reference.all_offsets(CAPACITY, retained)
        check_replay(atlas, reliable["start_atlas"], f"{profile} all seed classes")
        profiles[profile] = {
            "accepted": sorted(retained), "seed_classes": len(atlas),
            "formed": sum(candidate is not None for _, candidate in atlas),
            "max_attempts": max(attempts for attempts, _ in atlas),
            "atlas_sha256": sha256(canonical_json(atlas)).hexdigest(),
        }
    return {"receipt_checks": tries.summary(), "profiles": profiles}


def deployments(baseline, faults, *, execute):
    results = EvidenceDigest()
    for profile in ("standard", "repaired"):
        proven = baseline["profiles"][profile]
        routers = accepted(proven["candidate_receipts"])
        for expected, (flip, erase) in product(proven["retained"], faults):
            candidate = expected["candidate"]
            if execute:
                factory = RedundantFactory(Faults(flip, erase))
                actual = deploy(profile, candidate, routers[candidate], episode_factory=factory)
                check_replay(actual, expected, f"{profile} deployment and causal override")
            else:
                reference.check_deployment(profile, expected, routers[candidate])
            for row in expected["cases"]:
                results.record([profile, candidate, flip, erase, row])
    return results.summary()


def fresh_seeds(baseline, plan, *, execute):
    result = []
    archives = {}
    for run in plan["fresh_formations"]:
        profile, seed = run["profile"], run["seed"]
        bound = baseline["profiles"][profile]
        receipts = bound["candidate_receipts"]
        if profile not in archives:
            archives[profile] = archive_lines(receipts)
        required = reference_formation(seed, receipts, bound["start_atlas"], archives[profile])
        # The clean ring spends 4 operations per context; this ring spends eight reads and two trials.
        required["physical_operations"] = required["physical_operations"] // 4 * 10
        if execute:
            factory = RedundantFactory(Faults(run["flip"], run["erase"]))
            check_replay(formation(profile, seed, episode_factory=factory), required, "fresh noisy formation")
        result.append({**run, "formation": required})
    return result


def controls(baseline, *, execute):
    collision = [
        reference_word([0, 0, 0], 1, 2),
        reference_word([1, 1, 1], 0, 2),
    ]
    check_replay(collision[0], collision[1], "three-sample collision")
    if execute:
        frame = SampleFrame(size=3)
        for position, bit in enumerate(collision[0]):
            frame.receive(position, bit)
        try:
            frame.close()
        except ValueError as error:
            check_replay(str(error), "observation frame does not determine a unique bit", "fail closed")
        else:
            raise ValueError("ambiguous three-sample frame was accepted")
    return {"short_frame": {"observation": collision[0], "compatible_effects": [0, 1]},
            "blocked": baseline["profiles"]["blocked"]["diagnosis"]}


def evidence(path, *, execute):
    baseline, plan, binding = inputs(path)
    faults = placements(ACQUISITION_SIZE)
    report = {
        "version": plan["version"], "study": "framework-noise", "source": binding,
        "placements": len(faults), "frames": frames(execute=execute),
        "sensor_refinement": sensor_matrix(plan["profiles"], faults, execute=execute),
        "formation": census_and_seeds(baseline, plan, faults, execute=execute),
        "deployment": deployments(baseline, faults, execute=execute),
        "fresh": fresh_seeds(baseline, plan, execute=execute),
        "controls": controls(baseline, execute=execute),
    }
    actual = [report["placements"], report["frames"]["cases"], report["sensor_refinement"]["cases"],
              report["formation"]["receipt_checks"]["cases"], report["deployment"]["cases"]]
    keys = ("placements_per_acquisition", "frame_orders", "sensor_refinement_cases",
            "formation_census_candidates", "deployment_and_intervention_cases")
    check_replay(actual, [plan[key] for key in keys], "preregistered coverage")
    check_replay({k: v["formed"] for k, v in report["formation"]["profiles"].items()},
                 {"standard": CAPACITY, "repaired": CAPACITY, "blocked": 0}, "all-seed fault refinement")
    return report


def verify_noise(stored, baseline):
    required = evidence(baseline, execute=False)
    check_replay(stored, required, "bounded fault evidence")
    return required["sensor_refinement"]["cases"]
