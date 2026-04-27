from __future__ import annotations


# I keep the label set small enough to inspect by hand.
CAREER_LABELS: tuple[dict[str, object], ...] = (
    dict(
        key="religion_clergy",
        name="Religion and clergy",
        description=(
            "Careers in religious ministry, church administration, chaplaincy, "
            "or ordained service"
        ),
        examples=(
            "ordained priest",
            "curate",
            "vicar",
            "rector",
            "chaplain",
            "canon",
        ),
        high_precision_terms=(
            "ordained",
            "curate",
            "vicar",
            "rector",
            "chaplain",
            "deacon",
            "priest",
        ),
    ),
    dict(
        key="law",
        name="Law",
        description=(
            "Careers in the legal profession, courts, legal practice, or judicial "
            "office"
        ),
        examples=(
            "called to the bar",
            "barrister",
            "solicitor",
            "judge",
            "inner temple",
            "lincoln's inn",
        ),
        high_precision_terms=(
            "called to the bar",
            "barrister",
            "admitted solicitor",
            "practised as a special pleader",
            "solicitor",
        ),
    ),
    dict(
        key="military",
        name="Military",
        description=(
            "Careers in the army, navy, air force, militia, war service, or "
            "professional military command"
        ),
        examples=(
            "army officer",
            "captain",
            "lieutenant",
            "colonel",
            "naval officer",
            "served in the war",
        ),
        high_precision_terms=(
            "entered the army",
            "navy",
            "lieut",
            "capt",
            "colonel",
            "major",
            "served in the great war",
        ),
    ),
    dict(
        key="medicine",
        name="Medicine",
        description=(
            "Careers in medicine, surgery, hospitals, public health, or medical "
            "research and practice"
        ),
        examples=(
            "physician",
            "surgeon",
            "medical officer",
            "hospital",
            "doctor",
            "royal college of physicians",
        ),
        high_precision_terms=(
            "surgeon",
            "physician",
            "hospital",
            "medical officer",
            "m.r.c.s",
            "royal college of physicians",
        ),
    ),
    dict(
        key="education_school",
        name="School education",
        description=(
            "Careers in school teaching, headmasterships, tutoring, and secondary "
            "education"
        ),
        examples=(
            "assistant master",
            "head master",
            "schoolmaster",
            "grammar school",
            "college teacher",
            "private tutor",
        ),
        high_precision_terms=(
            "assistant master",
            "head master",
            "headmaster",
            "schoolmaster",
            "grammar school",
            "private tutor",
        ),
    ),
    dict(
        key="academia_research",
        name="Academia and research",
        description=(
            "Careers in universities, academic scholarship, lectureships, "
            "professorships, examinations, and research"
        ),
        examples=(
            "university lecturer",
            "professor",
            "fellow",
            "academic researcher",
            "examiner",
            "tripos",
        ),
        high_precision_terms=(
            "professor",
            "lecturer",
            "examiner",
            "tripos",
        ),
    ),
    dict(
        key="politics_government",
        name="Politics and elected government",
        description=(
            "Careers in elected politics, parliament, local government, "
            "ministerial office, or public political leadership"
        ),
        examples=(
            "member of parliament",
            "mayor",
            "councillor",
            "minister",
            "politician",
            "house of commons",
        ),
        high_precision_terms=(
            "member of parliament",
            "m.p.",
            "house of commons",
            "mayor",
            "councillor",
            "minister",
        ),
    ),
    dict(
        key="civil_service_administration",
        name="Civil service and administration",
        description=(
            "Careers in non-elected government administration, colonial service, "
            "diplomacy, public boards, or official departments"
        ),
        examples=(
            "civil servant",
            "colonial administrator",
            "government department",
            "diplomatic service",
            "commissioner",
            "registrar",
        ),
        high_precision_terms=(
            "civil service",
            "colonial service",
            "commissioner",
            "registrar",
            "government department",
            "diplomatic service",
        ),
    ),
    dict(
        key="business_industry",
        name="Business and industry",
        description=(
            "Careers in commerce, banking, management, trade, manufacturing, "
            "industry, or company leadership"
        ),
        examples=(
            "merchant",
            "banker",
            "company director",
            "manager",
            "brewing trade",
            "manufacturer",
        ),
        high_precision_terms=(
            "banker",
            "company director",
            "trade",
            "manufacturer",
        ),
    ),
    dict(
        key="writing_journalism",
        name="Writing, journalism, and publishing",
        description=(
            "Careers as authors, journalists, editors, correspondents, publishers, "
            "or literary professionals"
        ),
        examples=(
            "author",
            "journalist",
            "editor",
            "correspondent",
            "newspaper",
            "publisher",
        ),
        high_precision_terms=(
            "author",
            "journalist",
            "editor",
            "correspondent",
            "newspaper",
            "publisher",
        ),
    ),
    dict(
        key="science_engineering",
        name="Science and engineering",
        description=(
            "Careers in scientific, mathematical, technical, engineering, "
            "chemical, or inventive work"
        ),
        examples=(
            "engineer",
            "scientist",
            "chemist",
            "mathematician",
            "inventor",
            "technical expert",
        ),
        high_precision_terms=(
            "engineer",
            "scientist",
            "chemist",
            "mathematician",
            "inventor",
            "technical expert",
        ),
    ),
    dict(
        key="arts_culture",
        name="Arts and culture",
        description=(
            "Careers in visual art, music, theatre, architecture, museums, "
            "cultural institutions, or creative practice"
        ),
        examples=(
            "artist",
            "musician",
            "composer",
            "actor",
            "architect",
            "museum curator",
        ),
        high_precision_terms=(
            "artist",
            "musician",
            "composer",
            "actor",
            "architect",
            "museum",
        ),
    ),
    dict(
        key="agriculture_land",
        name="Agriculture and land",
        description=(
            "Careers or livelihoods in farming, land agency, estates, rural "
            "management, or agricultural work"
        ),
        examples=(
            "farmer",
            "land agent",
            "estate manager",
            "agriculture",
            "ranching",
            "went to farm",
        ),
        high_precision_terms=(
            "farmer",
            "farming",
            "land agent",
            "estate manager",
            "agriculture",
            "went to farm",
        ),
    ),
    dict(
        key="sports",
        name="Sports",
        description=(
            "Careers or notable activity in professional, organized, or elite "
            "sport"
        ),
        examples=(
            "football blue",
            "cricketer",
            "rugby player",
            "athlete",
            "rowing",
            "sportsman",
        ),
        high_precision_terms=(
            "football blue",
            "cricketer",
            "rugby",
            "athlete",
            "rowing",
            "sportsman",
        ),
    ),
)


LABEL_KEYS: tuple[str, ...] = tuple(label["key"] for label in CAREER_LABELS)


# Should I embed just "law" or a full prompt? I use prompts for clearer meaning.
def get_label_prompts() -> dict[str, str]:
    prompts = {}
    for label in CAREER_LABELS:
        examples = "; ".join(label["examples"])
        prompts[label["key"]] = (
            f"{label['name']}. {label['description']}. Examples: {examples}."
        )
    return prompts


# Keep a few high-precision terms for obvious historical phrases.
def get_high_precision_terms() -> dict[str, tuple[str, ...]]:
    return {
        label["key"]: label["high_precision_terms"]
        for label in CAREER_LABELS
    }
