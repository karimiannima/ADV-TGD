"""Describe matched before/after binary decisions without assuming known labels."""

import argparse
import json


def paired_summary(*, eligible, both_rejected, newly_accepted, newly_rejected, both_accepted,
                   before_only=None, after_only=None, neither_observed=None):
    """Summarize complete pairs and bound the change across the eligible roster."""
    cells = (both_rejected, newly_accepted, newly_rejected, both_accepted)
    if any(type(n) is not int for n in (eligible, *cells)):
        raise ValueError("counts must be integers")
    if eligible <= 0 or min(cells) < 0:
        raise ValueError("eligible must be positive and cell counts nonnegative")
    complete = sum(cells)
    missing = eligible - complete
    if missing < 0:
        raise ValueError("paired cells exceed the eligible roster size")
    pattern = {"before_only": before_only, "after_only": after_only, "neither_observed": neither_observed}
    if any(n is not None for n in pattern.values()):
        if any(type(n) is not int or n < 0 for n in pattern.values()):
            raise ValueError("supply all three nonnegative integer incomplete-pattern counts")
        if sum(pattern.values()) != missing:
            raise ValueError("incomplete-pattern counts must sum to eligible minus complete")
    else:
        pattern = None

    net = newly_accepted - newly_rejected
    return {
        "eligible": eligible,
        "complete": complete,
        "incomplete": missing,
        "incomplete_pattern": pattern,
        "both_rejected": both_rejected,
        "newly_accepted": newly_accepted,
        "newly_rejected": newly_rejected,
        "both_accepted": both_accepted,
        "complete_before_accepted": newly_rejected + both_accepted,
        "complete_after_accepted": newly_accepted + both_accepted,
        "complete_before_acceptance_fraction": (newly_rejected + both_accepted) / complete if complete else None,
        "complete_after_acceptance_fraction": (newly_accepted + both_accepted) / complete if complete else None,
        "complete_rate_resolution": 1 / complete if complete else None,
        "complete_net_new_accepts": net,
        "complete_acceptance_fraction_change": net / complete if complete else None,
        "complete_fraction_changed": (newly_accepted + newly_rejected) / complete if complete else None,
        # A missing matched pair can contribute -1, 0, or +1; these are not confidence limits.
        "eligible_acceptance_fraction_change_bounds": [(net - missing) / eligible, (net + missing) / eligible],
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for arg, help_text in (
        ("eligible", "pairs on the prespecified roster, including incomplete pairs"),
        ("both-rejected", "complete pairs rejected both times"),
        ("newly-accepted", "before rejected, after accepted"),
        ("newly-rejected", "before accepted, after rejected"),
        ("both-accepted", "complete pairs accepted both times"),
    ):
        parser.add_argument("--" + arg, type=int, required=True, help=help_text)
    for arg in ("before-only", "after-only", "neither-observed"):
        parser.add_argument("--" + arg, type=int, help="incomplete observation pattern (supply all three or none)")
    try:
        result = paired_summary(**vars(parser.parse_args(argv)))
    except ValueError as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
