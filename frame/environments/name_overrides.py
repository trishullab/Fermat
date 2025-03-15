"""
Temporary storage for name overrides in the FRAME system.

TODO(George; 3/13): This should be moved to a more configurable system
TODO(George; 3/13): Perhaps overrides should also come with manual translations to Z3,
                   and potential computational implementations.

For now, we keep it as a simple dictionary for ease of development.
"""

# Dictionary mapping final target names to sets of possible source names
# The structure allows multiple source names to map to the same target name
NAME_OVERRIDES = {
    "concepts": {
        "add": { # addition
            "iterate_(successor)",
        },
        "multiply": { # multiplication
            "iterate_(iterate_(successor))",
            "iterate_(add_with_zero)",
        },
        "one": {
            "specialize_(successor_eq_zero)",
            "constant_(successor_with_1)",
        },
        "power": { # exponentiation
            "iterate_(iterate_(iterate_(successor)))",
            "iterate_(multiply_with_one)",
        },
        "divides": { # divisibility
            "exists_(iterate_(iterate_(successor)))",
            "exists_(multiply_with_one)",
        },
        "is_even": {
            "specialize_(divides_at_0_to_2)",
        },
        "tau": {
            "size_of_(divides_over_1)",
        }
    },
    "conjectures": {}
} 