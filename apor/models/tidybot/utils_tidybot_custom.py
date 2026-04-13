from utils import constants


def construct_summarization_prompt(objects, receptacles, placements):
    """Constructs a summarization prompt for Tidybot (adapted from source)."""
    header = (
        "You will see several placement examples each ending with '# Summary:'.\n"
        "For the final block, output the full rule(s) on a single line immediately after '# Summary:' (no newline characters).\n"
        "Do not add explanations, code fences, or extra text.\n\n"
    )
    summarization_prompt = """{header}{template}

objects = {objects_str}
receptacles = {receptacles_str}
{placements_str}
# Summary:"""
    objects_str = "[" + ", ".join(map(lambda x: f'"{x}"', objects)) + "]"
    receptacles_str = "[" + ", ".join(map(lambda x: f'"{x}"', receptacles)) + "]"
    placements_str = "\n".join(
        map(lambda x: f'pick_and_place("{x[0]}", "{x[1]}")', placements)
    )
    return summarization_prompt.format(
        header=header,
        template=constants.TEMPLATE_PH,
        objects_str=objects_str,
        receptacles_str=receptacles_str,
        placements_str=placements_str,
    )


def construct_placement_prompt(
    unplaced_objects, receptacles, summary=None, placed_objects=None, placements=None
):
    """Constructs a placement prompt for Tidybot (adapted from source).

    Note that tidybot cannot interpret the placement of pre-arranged objects;
    however, the prompt can be extended to include already placed objects. Args
    to be used for this purpose are `placed_objects` and `placements`.
    """
    if placed_objects is not None or placements is not None:
        raise NotImplementedError("Tidybot cannot interpret pre-arranged objects.")
    placement_prompt = """{template}

# Summary: {summary}
objects = {objects_str}
receptacles = {receptacles_str}
pick_and_place("{first_object}","""
    objects_str = "[" + ", ".join(map(lambda x: f'"{x}"', unplaced_objects)) + "]"
    receptacles_str = "[" + ", ".join(map(lambda x: f'"{x}"', receptacles)) + "]"
    prompt = placement_prompt.format(
        template=constants.TEMPLATE_PH,
        summary=constants.SUMMARY_PH,
        objects_str=objects_str,
        receptacles_str=receptacles_str,
        first_object=unplaced_objects[0],
    )
    if summary:
        prompt = prompt.replace(constants.SUMMARY_PH, summary)
    return prompt
