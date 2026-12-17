import os

from dotenv import load_dotenv
from pymongo import AsyncMongoClient
from pymongo.errors import PyMongoError

load_dotenv()

MONGO_URL = os.getenv("MONGO_URL")


class Database:
    def __init__(self):
        self.client: AsyncMongoClient | None = None
        self.db = None

    async def connect(self, db_name: str = "app_db"):
        if self.client is not None:
            return
        self.client = AsyncMongoClient(MONGO_URL)
        self.db = self.client[db_name]
        try:
            await self.client.admin.command("ping")
            await self.db.list_collection_names()
            print("✅ Connected to MongoDB")
        except PyMongoError:
            self.db = None
            print("⚠️ MongoDB unavailable or unauthenticated; using in-memory fallback.")

    async def disconnect(self):
        if self.client is not None:
            await self.client.close()
            self.client = None
            self.db = None
            print("🔌 Disconnected from MongoDB")

    def get_db(self):
        if self.db is None:
            raise RuntimeError("Database not connected. Call `await db.connect()` first.")
        return self.db


db = Database()
