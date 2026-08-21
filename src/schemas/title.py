from pydantic import BaseModel


class GenerateTitleRequest(BaseModel):
    question: str
    answer: str


class GenerateTitleResponse(BaseModel):
    title: str
