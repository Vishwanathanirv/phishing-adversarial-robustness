"""
Feature Mutability Classification for Phishing URL Adversarial Evaluation.

Classifies each URL feature as:
  - PERMITTED: attacker can modify this feature (e.g., URL path, domain choice)
  - EXCLUDED: attacker cannot modify without breaking functionality (e.g., HTTPS cert)
  - DEPENDENT: computed from permitted features, must be recomputed after perturbation

This classification is central to realistic threat modeling: a phishing attacker
can register a new domain and craft a URL path, but cannot change WHOIS age or
the presence of a valid HTTPS certificate without real infrastructure investment.
"""

PERMITTED = "permitted"
EXCLUDED = "excluded"
DEPENDENT = "dependent"

FEATURE_MUTABILITY = {
    "url_length": DEPENDENT,
    "domain_length": DEPENDENT,
    "path_length": DEPENDENT,
    "query_length": DEPENDENT,
    "num_dots_domain": PERMITTED,
    "num_hyphens_domain": PERMITTED,
    "num_underscores_url": PERMITTED,
    "num_slashes_path": PERMITTED,
    "num_digits_domain": PERMITTED,
    "num_digits_url": DEPENDENT,
    "num_special_chars": DEPENDENT,
    "num_subdomains": PERMITTED,
    "num_query_params": PERMITTED,
    "digit_ratio_url": DEPENDENT,
    "special_char_ratio": DEPENDENT,
    "url_entropy": DEPENDENT,
    "domain_entropy": DEPENDENT,
    "path_entropy": DEPENDENT,
    "has_ip_address": PERMITTED,
    "has_at_symbol": PERMITTED,
    "has_double_slash_redirect": PERMITTED,
    "uses_https": EXCLUDED,
    "has_port": PERMITTED,
    "num_tokens": DEPENDENT,
    "avg_token_length": DEPENDENT,
    "max_token_length": DEPENDENT,
    "token_entropy": DEPENDENT,
    "tld_length": PERMITTED,
    "tld_is_common": PERMITTED,
}


def get_permitted_features() -> list:
    return sorted(k for k, v in FEATURE_MUTABILITY.items() if v == PERMITTED)


def get_excluded_features() -> list:
    return sorted(k for k, v in FEATURE_MUTABILITY.items() if v == EXCLUDED)


def get_dependent_features() -> list:
    return sorted(k for k, v in FEATURE_MUTABILITY.items() if v == DEPENDENT)


def get_permitted_indices(feature_names: list) -> list:
    return [i for i, f in enumerate(feature_names) if FEATURE_MUTABILITY.get(f) == PERMITTED]


def get_mutable_indices(feature_names: list) -> list:
    return [
        i for i, f in enumerate(feature_names)
        if FEATURE_MUTABILITY.get(f) in (PERMITTED, DEPENDENT)
    ]


def print_classification():
    print(f"{'Feature':<30} {'Class':<12}")
    print("-" * 42)
    for feat in sorted(FEATURE_MUTABILITY.keys()):
        print(f"{feat:<30} {FEATURE_MUTABILITY[feat]:<12}")
    print()
    print(f"Permitted: {len(get_permitted_features())}")
    print(f"Excluded:  {len(get_excluded_features())}")
    print(f"Dependent: {len(get_dependent_features())}")
    print(f"Total:     {len(FEATURE_MUTABILITY)}")


if __name__ == "__main__":
    print_classification()
