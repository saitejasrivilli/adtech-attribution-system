from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPBearer, HTTPAuthCredentials
import jwt
from datetime import datetime, timedelta
from typing import Optional

SECRET_KEY = "your-secret-key-change-in-production"
ALGORITHM = "HS256"
ACCESS_TOKEN_EXPIRE_MINUTES = 30

security = HTTPBearer()

# Role-based access control
ROLES = {
    "admin": ["read", "write", "delete", "configure"],
    "analyst": ["read", "write", "export"],
    "viewer": ["read"],
}


def create_access_token(user_id: str, role: str, expires_delta: Optional[timedelta] = None):
    to_encode = {"user_id": user_id, "role": role}
    if expires_delta:
        expire = datetime.utcnow() + expires_delta
    else:
        expire = datetime.utcnow() + timedelta(minutes=ACCESS_TOKEN_EXPIRE_MINUTES)
    
    to_encode.update({"exp": expire})
    encoded_jwt = jwt.encode(to_encode, SECRET_KEY, algorithm=ALGORITHM)
    return encoded_jwt


def verify_token(credentials: HTTPAuthCredentials = Depends(security)):
    try:
        payload = jwt.decode(credentials.credentials, SECRET_KEY, algorithms=[ALGORITHM])
        user_id: str = payload.get("user_id")
        role: str = payload.get("role")
        
        if user_id is None or role is None:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Invalid token",
            )
        return {"user_id": user_id, "role": role}
    except jwt.ExpiredSignatureError:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Token expired",
        )
    except jwt.InvalidTokenError:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid token",
        )


def check_permission(required_permission: str):
    async def permission_checker(token_data: dict = Depends(verify_token)):
        role = token_data.get("role")
        if role not in ROLES:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Invalid role",
            )
        
        if required_permission not in ROLES[role]:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=f"Permission '{required_permission}' denied for role '{role}'",
            )
        return token_data
    
    return permission_checker


# Demo users
DEMO_USERS = {
    "admin@company.com": {"password": "admin123", "role": "admin"},
    "analyst@company.com": {"password": "analyst123", "role": "analyst"},
    "viewer@company.com": {"password": "viewer123", "role": "viewer"},
}


def authenticate_user(email: str, password: str):
    user = DEMO_USERS.get(email)
    if not user or user["password"] != password:
        return None
    return {"email": email, "role": user["role"]}
