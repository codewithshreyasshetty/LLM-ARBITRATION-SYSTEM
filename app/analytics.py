"""Meta-analysis over stored verdicts: which critic finds the most issues,
which is overruled the most, which failure types are most common, and how
often critics agree vs disagree."""
from __future__ import annotations

from collections import Counter

from app.storage import all_verdicts_full


def compute_analytics() -> dict:
    verdicts = all_verdicts_full()
    if not verdicts:
        return {
            "total_arbitrations": 0,
            "issues_found_by_critic": {},
            "overrule_rate_by_critic": {},
            "common_failure_types": {},
            "agreement_rate": None,
        }

    issues_found = Counter()
    issues_confirmed = Counter()
    failure_types = Counter()
    total_disagreements = 0

    for v in verdicts:
        for report in v.get("critic_reports", []):
            dim = report["dimension"]
            issues_found[dim] += len(report.get("issues", []))
            for issue in report.get("issues", []):
                failure_types[issue["problem"][:60]] += 1

        confirmed_quotes = {ci["quote"].lower() for ci in v.get("confirmed_issues", [])}
        for report in v.get("critic_reports", []):
            dim = report["dimension"]
            for issue in report.get("issues", []):
                if issue["quote"].lower() not in confirmed_quotes:
                    pass  # counted as overruled below via dismissed_flags
        for dismissed in v.get("dismissed_flags", []):
            issues_confirmed[dismissed.get("original_critic", "unknown")] += 1

        total_disagreements += len(v.get("disagreements", []))

    overrule_rate = {
        dim: round(issues_confirmed[dim] / max(1, issues_found[dim]), 2) for dim in issues_found
    }

    return {
        "total_arbitrations": len(verdicts),
        "issues_found_by_critic": dict(issues_found),
        "overrule_rate_by_critic": overrule_rate,
        "common_failure_types": dict(failure_types.most_common(10)),
        "avg_disagreements_per_run": round(total_disagreements / len(verdicts), 2),
    }
