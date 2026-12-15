"""Rule-only RefCOCO supervision. Labels always stay in [outside, target] order."""
import random

MARKER = "<SEG>"


def instruction(query, classes, symbols, mode, reverse=False):
    if (len(classes) != 2 or len(symbols) != 2 or len(set(symbols)) != 2
            or any(type(n) is not int or not 0 <= n <= 9 for n in symbols)):
        raise ValueError("Rules require two distinct single-digit codes")
    if MARKER in query or any(MARKER in c for c in classes):
        raise ValueError("Unexpected marker in source")
    lines = [f"{name} = {code}" for name, code in zip(classes, symbols)]
    table = "\n".join(lines) + "\n"
    if mode in ("given", "echo"):
        mapping = "\n".join(lines[::-1] if reverse else lines)
        start = f"{query}\nUse this mask mapping:\n{mapping}\n"
        if mode == "given":
            return start + f"Reply with exactly {MARKER} to start segmentation.", MARKER
        start += "Repeat the mapping"
    elif mode == "assign":
        if abs(symbols[0] - symbols[1]) != 1:
            raise ValueError("Assignment needs consecutive digits")
        first, second = sorted(range(2), key=symbols.__getitem__)
        start = (f"{query}\nAssign consecutive digits starting at {symbols[first]} to "
                 f"{classes[first]} then {classes[second]}. Write the mapping")
    else:
        raise ValueError("Unknown rule")
    prompt = (start + f" in the order {classes[0]}, {classes[1]}, one 'name = digit' per line. "
              f"End with {MARKER} on its own line. No explanation.")
    return prompt, table + MARKER


def examples(row, index, seed):
    """Each non-fixed file contains adjacent counterfactual pairs for the same target."""
    rng = random.Random(f"{seed}/{index}")
    digits = rng.sample(range(10), 2)
    while set(digits) in ({3, 7}, {0, 1}):
        digits = rng.sample(range(10), 2)
    start = rng.randrange(9)
    for group, mode, pair in (
        ("fixed", "given", [0, 1]), ("paired", "given", [0, 1]),
        ("random", "given", digits), ("echo", "echo", digits),
        ("assign", "assign", [start, start + 1]), ("heldout", "given", [3, 7]),
    ):
        reverse = group in ("random", "echo") and bool(rng.randrange(2))
        for codes in ([pair] if group == "fixed" else [pair, pair[::-1]]):
            prompt, answer = instruction(row["query"], row["classes"], codes, mode, reverse)
            yield group, dict(row, mode=mode, symbols=codes, reverse=reverse,
                              prompt=prompt, answer=answer)


def read_rule(row):
    prompt, answer = instruction(row["query"], row["classes"], row["symbols"],
                                 row["mode"], row["reverse"])
    if row["prompt"] != prompt or row["answer"] != answer:
        raise ValueError("Rule prompt/target mismatch")
    # supervised_step encodes and appends the marker exactly once.
    return prompt, row["symbols"], answer.removesuffix(MARKER)


def paired(rows):
    from .shards import ShardedRows
    if isinstance(rows, ShardedRows):
        return True
    if rows is None or len(rows) % 2:
        return False
    keys = ("image", "mask", "classes", "query", "mode", "reverse")
    return all(a["symbols"] == b["symbols"][::-1] and all(a[k] == b[k] for k in keys)
               for a, b in zip(rows[::2], rows[1::2]))
