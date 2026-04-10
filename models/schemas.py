from pydantic import BaseModel, Field
from typing import List, Optional


class Contact(BaseModel):
    email: Optional[str] = ""
    phone: Optional[str] = ""
    location: Optional[str] = ""
    linkedin: Optional[str] = ""
    github: Optional[str] = ""


class EducationItem(BaseModel):
    degree: Optional[str] = ""
    institution: Optional[str] = ""
    start_date: Optional[str] = ""
    end_date: Optional[str] = ""
    details: Optional[str] = ""


class ExperienceItem(BaseModel):
    title: Optional[str] = ""
    company: Optional[str] = ""
    start_date: Optional[str] = ""
    end_date: Optional[str] = ""
    bullets: List[str] = Field(default_factory=list)


class ProjectItem(BaseModel):
    name: Optional[str] = ""
    context: Optional[str] = ""
    bullets: List[str] = Field(default_factory=list)


class BaseProfile(BaseModel):
    name: Optional[str] = ""
    headline: Optional[str] = ""
    summary: Optional[str] = ""
    contact: Contact = Field(default_factory=Contact)
    education: List[EducationItem] = Field(default_factory=list)
    experience: List[ExperienceItem] = Field(default_factory=list)
    projects: List[ProjectItem] = Field(default_factory=list)
    skills: List[str] = Field(default_factory=list)
    languages: List[str] = Field(default_factory=list)
    raw_materials: List[str] = Field(default_factory=list)
