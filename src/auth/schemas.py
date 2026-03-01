import uuid
from datetime import datetime
from typing import Literal, Optional

from pydantic import BaseModel, Field, model_validator


class UserCreateModel(BaseModel):
    first_name: str = Field(max_length=25)
    last_name: str = Field(max_length=25)
    phone: str = Field(max_length=15)
    email: str = Field(max_length=40)
    password: str = Field(min_length=6)
    role: Literal["buyer", "seller"]
    model_config = {
        "json_schema_extra": {
            "example": {
                "first_name": "John",
                "last_name": "Doe",
                "phone": "05050505050",
                "email": "johndoe123@co.com",
                "password": "testpass123",
                "role": "buyer",
            }
        }
    }


class UserModel(BaseModel):
    uid: uuid.UUID
    phone: str
    email: str
    first_name: str
    last_name: str
    password_hash: str = Field(exclude=True)
    created_at: datetime
    updated_at: datetime


class UserLoginModel(BaseModel):
    email: Optional[str] = Field(default=None, max_length=40)
    phone: Optional[str] = Field(default=None, max_length=15)
    password: str = Field(min_length=6)

    @model_validator(mode="after")
    def check_exactly_one_identifier(self) -> "UserLoginModel":
        has_email = self.email is not None
        has_phone = self.phone is not None
        if has_email and has_phone:
            raise ValueError("Provide either email or phone number, not both.")
        if not has_email and not has_phone:
            raise ValueError("Provide either an email or a phone number.")
        return self
