"""Optional first-round reconstruction with ordinal names and local resources."""
from copy import deepcopy
from pathlib import Path

from .consolidate import consolidation_records, general_records
from .documents import probe_facts, probe_records, wake_records
from .hops import EntityIndex, exact_match, first_line, greedy_chains
from .oracle import answer
from .pool import candidate_pool, fixed_panel
from .templates import EVAL_ATOMIC, EVAL_DERIVED
from .world import build_world


def select(generator, world, budget=800):
    pool = candidate_pool(world, world.seed, 1, 3000)
    index = EntityIndex(world.names_by_type())
    accepted = []
    for i in range(0, len(pool), 500):
        for x in greedy_chains(generator, index, "", pool[i:i+500], 16):
            if x["complete"]:
                mentor = x["hop1_answer"] if x["path"][0] == "mentor" else None
                accepted.append(dict(subject=x["subject"], relation=x["relation"],
                                     object=x["conclusion"], named_mentor=mentor))
                if len(accepted) == budget:
                    return accepted
    return accepted


def packet(world, arm, selected, general, steps=500):
    if arm not in ("A1", "A2", "A6"):
        raise ValueError("Unsupported policy")
    entries = [] if arm == "A1" else selected
    if arm == "A6":
        entries = [dict(x, object=answer(world, x["relation"], x["subject"])) for x in selected]
    return consolidation_records(arm, entries, wake_records(world), general_records(general, 1),
                                 steps, 32, world.seed, 1, scheme="mixed")


def evaluate(generator, world):
    pool = candidate_pool(world, world.seed, 1, 3000)
    prompts = [t.format(s=s) for r, s in pool for t in EVAL_DERIVED[r]]
    predictions = generator.greedy(prompts, 16, stop=["\n"])
    direct = [exact_match(first_line(y), answer(world, *pool[i//2])) for i, y in enumerate(predictions)]
    panel = fixed_panel(world, world.seed, 500)
    chains = greedy_chains(generator, EntityIndex(world.names_by_type()), "", panel, 16)
    return dict(direct_correct=sum(direct), forms=len(direct), panel=len(panel),
                chain_correct=sum(x["conclusion"] == answer(world, *k) for x, k in zip(chains, panel)))


def reconstruct(model_path, paragraphs, seed):
    """Two wake epochs, three branches and disposable lessons. No network or saving."""
    path = Path(model_path).resolve(strict=True)
    if not path.is_dir() or not paragraphs or not all(p.strip() for p in paragraphs):
        raise ValueError("Supply a local model directory and nonempty general paragraphs")
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from .generate import Generator
    from .training import ConsolidationTrainer, TrainSettings, WakeTrainer

    def settings(rng_seed, warmup=50):
        return TrainSettings(3e-5, "fp32-master-bf16-autocast", 32, 32, warmup, 0., 1., rng_seed, 64)

    world = build_world(seed)
    tok = AutoTokenizer.from_pretrained(path, local_files_only=True, trust_remote_code=False)
    parent = AutoModelForCausalLM.from_pretrained(path, dtype=torch.float32, local_files_only=True,
                                                 use_safetensors=True, trust_remote_code=False).to("cuda")
    wake = WakeTrainer(parent, tok, wake_records(world), settings(0))
    for _ in range(2):
        wake.train_epoch()
    del wake
    selected = select(Generator(parent, tok, 256), world)
    if len(selected) != 800:
        raise ValueError("Insufficient completed chains for a full roster")
    facts = probe_facts(world, seed)
    prompts = [EVAL_ATOMIC[r][0].format(s=s) for r, s, o in facts]
    lesson = probe_records(facts, 100, 32, seed)
    results = {}
    for arm in ("A1", "A2", "A6"):
        branch = deepcopy(parent)
        records, mix = packet(world, arm, selected, paragraphs)
        trainer = ConsolidationTrainer(branch, tok, records, settings(seed))
        trainer.train_steps(500)
        del trainer
        scores = evaluate(Generator(branch, tok, 256), world)
        # Discard each branch after its lesson. The untouched parent supplies the next branch.
        probe = ConsolidationTrainer(branch, tok, lesson, settings(seed, 0))
        curve = []
        for step in range(10, 101, 10):
            probe.train_steps(10)
            pred = Generator(branch, tok, 256).greedy(prompts, 16, stop=["\n"])
            curve.append(sum(exact_match(first_line(y), x[2]) for x, y in zip(facts, pred)))
        results[arm] = dict(scores, mix=mix, lesson_correct=curve)
        del probe, branch
    return results
