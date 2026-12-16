# Online Semantic Search API - Authentication
# Static token validation

import logging
from typing import Optional

from fastapi import HTTPException, Depends, status
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials

from .config import API_TOKEN, AUTH_ENABLED

logger = logging.getLogger(__name__)

security = HTTPBearer(auto_error=False)


def validate_token(token: str) -> bool:
    """
    Validate token against static token.
    
    Args:
        token: Bearer token to validate
        
    Returns:
        True if token matches, False otherwise
    """
    if not AUTH_ENABLED:
        logger.debug("Authentication disabled, accepting all tokens")
        return True
    
    return token == API_TOKEN


async def get_current_token(
    credentials: Optional[HTTPAuthorizationCredentials] = Depends(security)
) -> str:
    """
    Extract and validate Bearer token from Authorization header.
    
    Raises:
        HTTPException: 401 if token is missing or invalid
    """
    if not AUTH_ENABLED:
        return "auth_disabled"
    
    if not credentials:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing authorization header",
            headers={"WWW-Authenticate": "Bearer"}
        )
    
    token = credentials.credentials
    
    if not validate_token(token):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid token",
            headers={"WWW-Authenticate": "Bearer"}
        )
    
    return token

