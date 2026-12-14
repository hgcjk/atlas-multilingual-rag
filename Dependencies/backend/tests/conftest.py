import os

# Tests never call real APIs or need a populated .env.
os.environ["PROVIDER_MODE"] = "mock"
