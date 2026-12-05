from pydantic import BaseModel, Field, field_validator


class ChatMessage(BaseModel):

    role: str = Field(
        pattern="^(user|assistant)$"
    )

    content: str = Field(
        min_length=1,
        max_length=4000,
    )

    @field_validator("content")
    @classmethod
    def validate_content(cls, value: str) -> str:
        value = value.strip()

        if not value:
            raise ValueError("Chat message cannot be empty.")

        return value


class QueryRequest(BaseModel):

    question: str = Field(
        min_length=1,
        max_length=2000,
    )

    top_k: int = Field(
        default=5,
        ge=1,
        le=20,
    )

    chat_history: list[ChatMessage] = Field(
        default_factory=list,
        max_length=12,
    )

    @field_validator("question")
    @classmethod
    def validate_question(cls, value: str) -> str:
        value = value.strip()

        if not value:
            raise ValueError("Question cannot be empty.")

        return value
