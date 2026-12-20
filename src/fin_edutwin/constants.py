"""Fixed vocabularies used across generators. Changing these changes the data contract."""

from enum import Enum

GENDER_CATEGORIES = ("Female", "Male", "Nonbinary", "PreferNotToSay")
SOCIOECONOMIC_CATEGORIES = ("Low", "LowerMiddle", "Middle", "UpperMiddle", "High")
GEOGRAPHIC_REGIONS = ("North", "South", "East", "West", "Central", "Metro", "Rural")
URBAN_RURAL = ("Urban", "Suburban", "Rural")

INSTITUTION_TYPES = ("PublicUniversity", "PrivateUniversity", "TechnicalCollege", "CommunityCollege")
FUNDING_MODELS = ("Government", "Mixed", "Endowment", "TuitionDriven")
INSTITUTION_SIZE = ("Small", "Medium", "Large", "VeryLarge")
INSTITUTION_AGE = ("Established", "Growing", "New")

DISCIPLINE_CATEGORIES = (
    "Engineering", "Business", "HealthSciences", "Humanities",
    "SocialSciences", "NaturalSciences", "Education", "Arts",
)
PROGRAMME_LEVELS = ("Undergraduate", "Postgraduate")
ACADEMIC_TERMS = ("Fall", "Spring")
RETENTION_STATUS = ("Retained", "Dropped", "Graduated", "OnLeave")
COMPLETION_STATUS = ("InProgress", "Completed", "DroppedOut")

FINANCIAL_SUPPORT_STATUS = ("SelfFunded", "PartialScholarship", "FullScholarship", "LoanAssisted")

class OutcomeLabel(str, Enum):
    """Re-exported as an Enum for schema references."""

    SUCCESS = "success"
    AT_RISK = "at_risk"
    LOW_RISK = "low_risk"
    HIGH_RISK = "high_risk"