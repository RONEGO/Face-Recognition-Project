import os
from secrets import token_urlsafe

# Set an isolated signing key before pytest imports the application.
os.environ["JWT_SECRET"] = token_urlsafe(32)
