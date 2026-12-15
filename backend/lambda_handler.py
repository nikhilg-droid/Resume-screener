"""AWS Lambda entry point (container image, invoked through a Lambda Function URL).
Mangum turns Function URL events into ASGI requests for the FastAPI app."""
from mangum import Mangum

from resume_screener.main import app

handler = Mangum(app, lifespan="off")
