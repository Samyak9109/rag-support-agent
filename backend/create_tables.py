from app.db import Base, engine
from app import models   # import so models register with Base

Base.metadata.create_all(bind=engine)
print("Tables created.")