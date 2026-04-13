"""Functions to run and evaluate tidybot."""


def parse_summary(summarization_completion):
    """Parse LLM generated summary (adapted from source)."""
    lines = [
        l for l in map(str.strip, summarization_completion.split("\n")) if len(l) > 0
    ]
    if len(lines) > 1:
        print("Warning: Using first line of multi-line summary")
    return lines[0]


def _replace_right(source, target, replacement, replacements=None):
    """Replace occurrences from the right (source tidied from PARSEC)."""
    return replacement.join(source.rsplit(target, replacements))


def parse_placements(placement_completion, objects):
    """Parse LLM generated object placements (adapted from source)."""
    placements = []
    first_line = True
    for line in placement_completion.strip().split("\n"):
        if first_line:
            obj = objects[0]
            recep = line
            first_line = False
        else:
            if len(line) == 0:
                print("Warning: Stopping since newline was encountered")
                break
            placement_args = line.split(",")
            if len(placement_args) != 2:
                print("Warning: Skipping invalid placement")
                continue
            obj, recep = placement_args
            if "(" in obj:
                obj = obj.split("(")[1].strip().replace('"', "")
            else:
                print("Warning: Found possibly invalid placement")
                obj = obj.strip().replace('"', "")
        recep = _replace_right(recep.strip(), ")", "", 1)
        recep = recep.replace('"', "")
        placements.append([obj, recep])
    return placements
