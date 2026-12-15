"""Build segmentation prompts and supervised responses in mask-index order."""
import random

MARKER = "<SEG>"


def instruction(query, classes, symbols, mode, reverse=False, explanation=None):
    if (not 2 <= len(classes) <= 10 or len(classes) != len(set(classes))
            or len(symbols) != len(classes) or len(set(symbols)) != len(classes)
            or any(type(n) is not int or not 0 <= n <= 9 for n in symbols)):
        raise ValueError("Rules require a distinct single digit for each class")
    if MARKER in query or any(MARKER in c for c in classes):
        raise ValueError("Unexpected marker in source")
    lines = [f"{name} = {code}" for name, code in zip(classes, symbols)]
    table = "\n".join(lines) + "\n"
    if mode == "discover":
        order = "descending" if reverse else "ascending"
        expected = list(range(len(classes)))
        if (classes[0] != "other" or classes[1:] != sorted(classes[1:])
                or symbols != (expected[::-1] if reverse else expected)):
            raise ValueError("Noncanonical class list or assignment")
        return (f"{query}\nList other first, then the visible classes alphabetically. "
                f"For K named classes plus other, assign the digits 0 to K in {order} "
                f"order. Write one 'name = digit' per line. "
                f"End with {MARKER} on its own line.", table + MARKER)
    if mode in ("given", "echo", "explain"):
        mapping = "\n".join(lines[::-1] if reverse else lines)
        start = f"{query}\nUse this mask mapping:\n{mapping}\n"
        if mode == "given":
            return start + f"Reply with exactly {MARKER} to start segmentation.", MARKER
        if mode == "explain":
            if not explanation or not explanation.strip() or MARKER in explanation:
                raise ValueError("Missing or invalid reference explanation")
            return (start + f"Repeat the mapping in the given order, explain which region "
                    f"answers the question, then end with {MARKER} on its own line.",
                    mapping + "\n" + explanation.strip() + "\n" + MARKER)
        start += "Repeat the mapping"
    elif mode == "assign":
        if len(symbols) != 2 or abs(symbols[0] - symbols[1]) != 1:
            raise ValueError("Assignment needs consecutive digits")
        first, second = sorted(range(2), key=symbols.__getitem__)
        start = (f"{query}\nAssign consecutive digits starting at {symbols[first]} to "
                 f"{classes[first]} then {classes[second]}. Write the mapping")
    else:
        raise ValueError("Unknown rule")
    prompt = (start + f" in the order {', '.join(classes)}, one 'name = digit' per line. "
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
        ("01echo", "echo", [0, 1]),
        ("random", "given", digits), ("echo", "echo", digits),
        ("assign", "assign", [start, start + 1]), ("heldout", "given", [3, 7]),
    ):
        reverse = group in ("random", "echo") and bool(rng.randrange(2))
        for codes in ([pair] if group == "fixed" else [pair, pair[::-1]]):
            prompt, answer = instruction(row["query"], row["classes"], codes, mode, reverse)
            yield group, dict(row, mode=mode, symbols=codes, reverse=reverse,
                              prompt=prompt, answer=answer)


def read_rule(row, *, echo=False):
    prompt, answer = instruction(row["query"], row["classes"], row["symbols"],
                                 row["mode"], row["reverse"], row.get("explanation"))
    if row["prompt"] != prompt or row["answer"] != answer:
        raise ValueError("Rule prompt/target mismatch")
    if echo and row["mode"] == "given":
        prompt, answer = instruction(row["query"], row["classes"], row["symbols"],
                                     "echo", row["reverse"])
    # supervised_step encodes and appends the marker exactly once.
    return prompt, row["symbols"], answer.removesuffix(MARKER)


def paired(rows):
    from .shards import ShardedRows
    if isinstance(rows, ShardedRows):
        return rows.paired
    if rows is None or len(rows) % 2:
        return False
    keys = ("image", "mask", "classes", "query", "mode")
    return all(a["symbols"] == b["symbols"][::-1] and all(a[k] == b[k] for k in keys)
               and (a["reverse"] != b["reverse"]) == (a["mode"] == "discover")
               for a, b in zip(rows[::2], rows[1::2]))
