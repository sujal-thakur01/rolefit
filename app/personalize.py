"""Personalized resume matching and deterministic reranking.

The resume text and extracted ResumeProfile are kept strictly in memory for the
duration of a request and never stored or logged.
"""

from datetime import datetime, timezone

from app.config import get_settings
from app.llm import structured
from app.schemas import ResumeProfile

W_CE = 0.55
W_SKILL = 0.25
W_SENIORITY = 0.10
W_RECENCY = 0.10

SENIORITY_ORDER = ("intern", "junior", "mid", "senior", "staff")
_SENIORITY_INDEX = {level: idx for idx, level in enumerate(SENIORITY_ORDER)}

MIN_PROFILE_SKILLS = 3
MAX_PROFILE_SKILLS = 30
FALLBACK_QUERY = "software engineer"

RESUME_PROFILE_SYSTEM = """Extract a concise structured profile from the resume text.

Return:
- skills: technical skills, languages, frameworks, and tools mentioned, lowercase, max 30.
- seniority: one of intern, junior, mid, senior, staff, or unknown.
- years_experience: approximate total years of relevant experience as a non-negative integer (0 if unknown).
- target_roles: up to 5 concise target job titles that fit the candidate.
- work_mode: preferred work mode (remote, hybrid, onsite, or unknown)."""


def normalize_profile(profile: ResumeProfile) -> ResumeProfile:
    """Lowercase, deduplicate, and cap extracted profile skills and target roles."""
    seen_skills: list[str] = []
    seen_set: set[str] = set()
    for raw in profile.skills:
        skill = raw.strip().lower()
        if skill and skill not in seen_set:
            seen_set.add(skill)
            seen_skills.append(skill)
            if len(seen_skills) >= MAX_PROFILE_SKILLS:
                break

    roles: list[str] = []
    role_set: set[str] = set()
    for raw in profile.target_roles:
        role = raw.strip()
        key = role.lower()
        if role and key not in role_set:
            role_set.add(key)
            roles.append(role)

    return profile.model_copy(update={"skills": seen_skills, "target_roles": roles})


async def extract_resume_profile(
    resume: str, *, structured_fn=None
) -> ResumeProfile | None:
    """Extract ResumeProfile from resume text in memory; return None on failure."""
    settings = get_settings()
    fn = structured if structured_fn is None else structured_fn
    try:
        profile = await fn(
            model=settings.extract_model,
            system=RESUME_PROFILE_SYSTEM,
            user=resume[: settings.max_resume_chars],
            schema=ResumeProfile,
        )
    except Exception:  # noqa: BLE001 - cold-start fallback; never log resume or error details
        return None
    if not isinstance(profile, ResumeProfile):
        return None
    return normalize_profile(profile)


def build_profile_query(profile: ResumeProfile | None) -> str:
    """Build a short retrieval query from target roles and top skills."""
    if profile is None:
        return FALLBACK_QUERY
    parts: list[str] = []
    parts.extend(r.strip() for r in profile.target_roles[:3] if r.strip())
    parts.extend(s.strip().lower() for s in profile.skills[:10] if s.strip())
    query = " ".join(parts).strip()
    return query or FALLBACK_QUERY


def _normalize_seniority(value: str | None) -> str | None:
    if not value:
        return None
    norm = value.strip().lower()
    if norm == "staff+":
        norm = "staff"
    return norm if norm in _SENIORITY_INDEX else None


def compute_skill_score(
    profile_skills: set[str], job_stack: list[str] | None
) -> tuple[float, list[str], list[str]]:
    """Return (skill_score, matched_skills, missing_skills)."""
    norm_stack: list[str] = []
    seen: set[str] = set()
    for item in job_stack or []:
        s = str(item).strip().lower()
        if s and s not in seen:
            seen.add(s)
            norm_stack.append(s)

    if not norm_stack:
        return 0.5, [], []

    matched = [s for s in norm_stack if s in profile_skills]
    missing = [s for s in norm_stack if s not in profile_skills]
    return len(matched) / len(norm_stack), matched, missing


def compute_seniority_score(
    profile_seniority: str | None, job_seniority: str | None
) -> float:
    """1.0 exact match, 0.5 one level apart or either unknown, 0.0 otherwise."""
    p_lvl = _normalize_seniority(profile_seniority)
    j_lvl = _normalize_seniority(job_seniority)
    if p_lvl is None or j_lvl is None:
        return 0.5
    diff = abs(_SENIORITY_INDEX[p_lvl] - _SENIORITY_INDEX[j_lvl])
    if diff == 0:
        return 1.0
    if diff == 1:
        return 0.5
    return 0.0


def compute_recency_score(
    posted_at: datetime | str | None, now: datetime | None = None
) -> float:
    """Exponential decay with a 30-day half-life: 0.5 ** (age_days / 30)."""
    if posted_at is None:
        return 0.5
    if isinstance(posted_at, str):
        try:
            posted_dt = datetime.fromisoformat(posted_at)
        except ValueError:
            return 0.5
    else:
        posted_dt = posted_at
    if posted_dt.tzinfo is None:
        posted_dt = posted_dt.replace(tzinfo=timezone.utc)

    check_now = datetime.now(timezone.utc) if now is None else now
    if check_now.tzinfo is None:
        check_now = check_now.replace(tzinfo=timezone.utc)

    age_days = max(0.0, (check_now - posted_dt).total_seconds() / 86400.0)
    return 0.5 ** (age_days / 30.0)


def compute_final_score(
    ce: float, skill: float, seniority: float, recency: float
) -> float:
    """Weighted linear combination of cross-encoder, skill, seniority, and recency."""
    return W_CE * ce + W_SKILL * skill + W_SENIORITY * seniority + W_RECENCY * recency


def format_fit_and_gap(
    matched: list[str], missing: list[str]
) -> tuple[str | None, str | None]:
    """Format deterministic why_it_fits and whats_missing strings with no LLM call."""
    why = f"Matches: {', '.join(matched)}" if matched else None
    gap = ", ".join(missing) if missing else None
    return why, gap


def personalize_rerank(
    profile: ResumeProfile | None,
    rows: list[dict],
    top_n: int = 8,
    now: datetime | None = None,
) -> tuple[list[dict], bool]:
    """Pure reranking over cross-encoder top-30 candidates.

    Falls back to cross-encoder order (personalized=False) when profile is None
    or has fewer than MIN_PROFILE_SKILLS skills.
    """
    if not rows:
        personalized = profile is not None and len(profile.skills) >= MIN_PROFILE_SKILLS
        return [], personalized

    pool = rows[:30]
    profile_skills = (
        {s.strip().lower() for s in profile.skills if s.strip()}
        if profile is not None
        else set()
    )
    cold_start = profile is None or len(profile_skills) < MIN_PROFILE_SKILLS

    out: list[dict] = []
    for r in pool:
        row = dict(r)
        ce = float(row.get("score") or 0.0)
        skill, matched, missing = compute_skill_score(profile_skills, row.get("stack"))
        why, gap = format_fit_and_gap(matched, missing)
        row["why_it_fits"] = why
        row["whats_missing"] = gap

        if cold_start:
            row["score"] = ce
        else:
            seniority = compute_seniority_score(
                profile.seniority, row.get("seniority")
            )
            recency = compute_recency_score(row.get("posted_at"), now=now)
            row["score"] = compute_final_score(ce, skill, seniority, recency)

        out.append(row)

    out.sort(key=lambda r: r["score"], reverse=True)
    return out[:top_n], not cold_start
